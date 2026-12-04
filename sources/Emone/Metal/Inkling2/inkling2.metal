#include <metal_stdlib>
using namespace metal;

// ============================================================================
// inkling2 — Inkling 2's routed-expert formats on GPUs with no FP4/FP8 units.
//
// Compiled as its own library (`MetalContext.moduleLibrary`, module
// "inkling2"), not into the shared runtime library, so a defect here cannot
// stop any other model from loading.
//
// Layouts are the checkpoint's, per expert, row-major (see
// `benchmark/inkling2_ref.py`, which is the ground truth these are tested
// against through `Inkling2Ref`):
//   NVFP4  weight [rows, cols/2] bytes, element 2k in the LOW nibble of byte k;
//          scale  [rows, cols/16] E4M3FN, finite and nonnegative;
//          value = E2M1 * E4M3(scale) * outer, outer = amax / denominator.
//   MXFP8  weight [rows, cols] E4M3FN;
//          scale  [rows, cols/32] UE8M0;
//          value = E4M3 * 2^(scale - 127).
//   w13    gate and up interleaved by row: row 2i gate i, row 2i+1 up i.
//
// Decoding, with no lookup table:
//   E2M1 -> fp16 bits ((n & 8) << 12) | ((n & 7) << 9) is the value * 2^-14.
//   E4M3 -> fp16 bits ((c & 0x80) << 8) | ((c & 0x7F) << 7) is the value * 2^-8.
//   UE8M0 * 2^8 -> f32 bits (s + 8) << 23, exact for s <= 246 (larger scales
//   overflow f32 on any nonzero weight anyway).
// The 2^14 and 2^8 are folded into the per-block scale. These identities are
// checked over every code in `test_inkling2_ref.KernelDecodeTest`.
//
// Little-endian loads make nibble i of a uint the i-th element (NVFP4) and
// byte i the i-th element (MXFP8).
//
// First cut, for correctness: one simdgroup per output row, eight rows per
// threadgroup, lanes striding over scale blocks. Not tuned; the qmv_fast
// layout (several rows per simdgroup, x in registers) comes after the Mac has
// measured this one.
// ============================================================================

constant constexpr uint kRowsPerTG = 8;
constant constexpr uint kNvfp4Block = 16;
constant constexpr uint kMxfp8Block = 32;

static inline float e2m1_x2m14(uint n) {
    return float(as_type<half>(ushort(((n & 0x8u) << 12) | ((n & 0x7u) << 9))));
}

static inline float e4m3_x2m8(uint c) {
    return float(as_type<half>(ushort(((c & 0x80u) << 8) | ((c & 0x7Fu) << 7))));
}

static inline float ue8m0_x2p8(uint s) {
    return as_type<float>((s + 8u) << 23);
}

// Elements 0..7 packed in one little-endian uint, against x[0..7].
static inline float nvfp4_dot8(uint word, half4 a, half4 b) {
    float acc = 0.0f;
    acc += e2m1_x2m14(word)        * float(a.x);
    acc += e2m1_x2m14(word >> 4)   * float(a.y);
    acc += e2m1_x2m14(word >> 8)   * float(a.z);
    acc += e2m1_x2m14(word >> 12)  * float(a.w);
    acc += e2m1_x2m14(word >> 16)  * float(b.x);
    acc += e2m1_x2m14(word >> 20)  * float(b.y);
    acc += e2m1_x2m14(word >> 24)  * float(b.z);
    acc += e2m1_x2m14(word >> 28)  * float(b.w);
    return acc;
}

// Elements 0..3 as four E4M3 bytes in one little-endian uint, against x[0..3].
static inline float mxfp8_dot4(uint word, half4 a) {
    return e4m3_x2m8(word & 0xFFu)          * float(a.x)
         + e4m3_x2m8((word >> 8) & 0xFFu)   * float(a.y)
         + e4m3_x2m8((word >> 16) & 0xFFu)  * float(a.z)
         + e4m3_x2m8(word >> 24)            * float(a.w);
}

struct NVFP4 {
    static inline ulong row_bytes(uint cols)   { return ulong(cols / 2); }
    static inline ulong scale_bytes(uint cols) { return ulong(cols / kNvfp4Block); }

    // One row against x, without the outer scale. Needs cols % 16 == 0, the
    // row 8-byte aligned and x 8-byte aligned.
    static inline float row_dot(device const uchar* w, device const uchar* s,
                                device const half* x, uint cols, uint lane) {
        const uint nb = cols / kNvfp4Block;
        float acc = 0.0f;
        for (uint b = lane; b < nb; b += 32) {
            const uint2 q = *(device const uint2*)(w + b * 8u);
            device const half4* xb = (device const half4*)(x + b * kNvfp4Block);
            const float part = nvfp4_dot8(q.x, xb[0], xb[1]) + nvfp4_dot8(q.y, xb[2], xb[3]);
            acc += part * e4m3_x2m8(uint(s[b]));
        }
        return acc * 4194304.0f;  // 2^14 * 2^8
    }
};

struct MXFP8 {
    static inline ulong row_bytes(uint cols)   { return ulong(cols); }
    static inline ulong scale_bytes(uint cols) { return ulong(cols / kMxfp8Block); }

    // One row against x. Needs cols % 32 == 0, the row 16-byte aligned and x
    // 8-byte aligned. The outer scale is 1.
    static inline float row_dot(device const uchar* w, device const uchar* s,
                                device const half* x, uint cols, uint lane) {
        const uint nb = cols / kMxfp8Block;
        float acc = 0.0f;
        for (uint b = lane; b < nb; b += 32) {
            device const uint4* q = (device const uint4*)(w + b * kMxfp8Block);
            device const half4* xb = (device const half4*)(x + b * kMxfp8Block);
            const uint4 lo = q[0];
            const uint4 hi = q[1];
            float part = mxfp8_dot4(lo.x, xb[0]) + mxfp8_dot4(lo.y, xb[1])
                       + mxfp8_dot4(lo.z, xb[2]) + mxfp8_dot4(lo.w, xb[3])
                       + mxfp8_dot4(hi.x, xb[4]) + mxfp8_dot4(hi.y, xb[5])
                       + mxfp8_dot4(hi.z, xb[6]) + mxfp8_dot4(hi.w, xb[7]);
            acc += part * ue8m0_x2p8(uint(s[b]));
        }
        return acc;
    }
};

// ---------------------------------------------------------------------------
// y[m] = outer * sum_n W[m, n] x[n]
// Grid: ceil(M / 8) threadgroups of 256 threads.
// ---------------------------------------------------------------------------
template <typename F>
[[kernel]] void inkling2_gemv(
    device const uchar* w       [[buffer(0)]],
    device const uchar* scales  [[buffer(1)]],
    device const half*  x       [[buffer(2)]],
    device half*        y       [[buffer(3)]],
    constant uint&      M       [[buffer(4)]],
    constant uint&      N       [[buffer(5)]],
    constant float&     outer   [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg * kRowsPerTG + sg;
    if (row >= M) return;
    const float acc = F::row_dot(w + ulong(row) * F::row_bytes(N),
                                 scales + ulong(row) * F::scale_bytes(N), x, N, lane);
    const float total = simd_sum(acc);
    if (lane == 0) y[row] = half(total * outer);
}

#define INKLING2_INSTANTIATE(NAME, ...) \
    template [[host_name(NAME)]] [[kernel]] decltype(__VA_ARGS__) __VA_ARGS__;

INKLING2_INSTANTIATE("inkling2_gemv_nvfp4", inkling2_gemv<NVFP4>)
INKLING2_INSTANTIATE("inkling2_gemv_mxfp8", inkling2_gemv<MXFP8>)

// ---------------------------------------------------------------------------
// Gate-up with situ, for each routed expert of one token.
//   h[k, i] = situ(gate_e[i] . x, up_e[i] . x),  e = ids[k]
// with gate_e[i] = w13 row 2i and up_e[i] = w13 row 2i+1, so one simdgroup
// reads two adjacent rows. situ(g, u) = beta*tanh(g/beta)*sigmoid(g) *
// (lb > 0 ? lb*tanh(u/lb) : u).
// Grid: (ceil(nFF / 8), topK) threadgroups of 256 threads.
// `outer` is float[E] (NVFP4 amax/denominator); MXFP8 ignores it.
// ---------------------------------------------------------------------------
static inline float inkling2_situ(float g, float u, float beta, float lb) {
    // precise::, because the library compiles with fast math and these run
    // once per output, not per weight. sigmoid via tanh never forms exp(+inf).
    const float sig = 0.5f + 0.5f * precise::tanh(0.5f * g);
    const float act = beta * precise::tanh(g / beta) * sig;
    return act * (lb > 0.0f ? lb * precise::tanh(u / lb) : u);
}

template <typename F, bool kOuter>
[[kernel]] void inkling2_gate_up_situ(
    device const uchar* w13     [[buffer(0)]],
    device const uchar* s13     [[buffer(1)]],
    device const float* outer   [[buffer(2)]],
    device const uint*  ids     [[buffer(3)]],
    device const half*  x       [[buffer(4)]],
    device half*        h       [[buffer(5)]],
    constant uint&      nFF     [[buffer(6)]],
    constant uint&      hidden  [[buffer(7)]],
    constant float&     beta    [[buffer(8)]],
    constant float&     lb      [[buffer(9)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint i = tg.x * kRowsPerTG + sg;
    const uint k = tg.y;
    if (i >= nFF) return;
    const uint e = ids[k];
    const ulong rows = 2ul * ulong(nFF);
    const ulong rb = F::row_bytes(hidden);
    const ulong sb = F::scale_bytes(hidden);
    device const uchar* we = w13 + ulong(e) * rows * rb;
    device const uchar* se = s13 + ulong(e) * rows * sb;
    const ulong gate_row = 2ul * ulong(i);
    float g = simd_sum(F::row_dot(we + gate_row * rb, se + gate_row * sb, x, hidden, lane));
    float u = simd_sum(F::row_dot(we + (gate_row + 1) * rb, se + (gate_row + 1) * sb, x, hidden, lane));
    if (kOuter) {
        g *= outer[e];
        u *= outer[e];
    }
    if (lane == 0) h[ulong(k) * nFF + i] = half(inkling2_situ(g, u, beta, lb));
}

INKLING2_INSTANTIATE("inkling2_gate_up_situ_nvfp4", inkling2_gate_up_situ<NVFP4, true>)
INKLING2_INSTANTIATE("inkling2_gate_up_situ_mxfp8", inkling2_gate_up_situ<MXFP8, false>)

// ---------------------------------------------------------------------------
// Down projection and the weighted combine, for one token.
//   y[j] = sum_k weights[k] * outer[e_k] * (down_{e_k}[j] . h[k]),  e_k = ids[k]
// `weights` are the routing weights, already normalized and scaled.
// Grid: ceil(hidden / 8) threadgroups of 256 threads.
// ---------------------------------------------------------------------------
template <typename F, bool kOuter>
[[kernel]] void inkling2_down_combine(
    device const uchar* w2      [[buffer(0)]],
    device const uchar* s2      [[buffer(1)]],
    device const float* outer   [[buffer(2)]],
    device const uint*  ids     [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    device const half*  h       [[buffer(5)]],
    device half*        y       [[buffer(6)]],
    constant uint&      hidden  [[buffer(7)]],
    constant uint&      nFF     [[buffer(8)]],
    constant uint&      topK    [[buffer(9)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg * kRowsPerTG + sg;
    if (j >= hidden) return;
    const ulong rb = F::row_bytes(nFF);
    const ulong sb = F::scale_bytes(nFF);
    float acc = 0.0f;
    for (uint k = 0; k < topK; ++k) {
        const uint e = ids[k];
        device const uchar* we = w2 + (ulong(e) * hidden + j) * rb;
        device const uchar* se = s2 + (ulong(e) * hidden + j) * sb;
        float d = F::row_dot(we, se, h + ulong(k) * nFF, nFF, lane);
        if (kOuter) d *= outer[e];
        acc += weights[k] * d;
    }
    const float total = simd_sum(acc);
    if (lane == 0) y[j] = half(total);
}

INKLING2_INSTANTIATE("inkling2_down_combine_nvfp4", inkling2_down_combine<NVFP4, true>)
INKLING2_INSTANTIATE("inkling2_down_combine_mxfp8", inkling2_down_combine<MXFP8, false>)

// ---------------------------------------------------------------------------
// Router, in two steps. Its output, `ids` (uint[topK]) and `weights`
// (float[topK]) best first, is exactly what `inkling2_gate_up_situ` and
// `inkling2_down_combine` take: that pair is the one contract between them.
//
// Step 1: logits[e] = W[e, :] . x, W bfloat16 [E, hidden], accumulated in
// float. Grid: ceil(E / 8) threadgroups of 256 threads. The router is a few
// hundred KB, so this is plain strided loads, no vectorizing.
// ---------------------------------------------------------------------------
[[kernel]] void inkling2_router_logits(
    device const bfloat* W      [[buffer(0)]],
    device const half*   x      [[buffer(1)]],
    device float*        logits [[buffer(2)]],
    constant uint&       E      [[buffer(3)]],
    constant uint&       hidden [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint e = tg * kRowsPerTG + sg;
    if (e >= E) return;
    device const bfloat* row = W + ulong(e) * hidden;
    float acc = 0.0f;
    for (uint i = lane; i < hidden; i += 32) acc = fma(float(row[i]), float(x[i]), acc);
    const float total = simd_sum(acc);
    if (lane == 0) logits[e] = total;
}

// Step 2: sigmoid, choose topK on sigmoid + bias, weigh with the unbiased
// sigmoid normalized over the chosen ones, times routeScale. One simdgroup:
// each lane holds E/32 experts in registers, and each of the topK rounds is a
// simd max over the scores and then a simd min over the ids that reach it,
// so ties go to the lower id, as in the reference. A NaN score counts as
// -inf, so it is chosen only once nothing finite is left.
// Grid: one threadgroup of 32 threads. Needs E <= 1024 and topK <= min(E, 32).
// `hasBias` 0 means no correction bias (and `bias` is not read).
// ---------------------------------------------------------------------------
constant constexpr uint kRouterMaxPerLane = 32;   // E <= 1024

[[kernel]] void inkling2_router_select(
    device const float* logits     [[buffer(0)]],
    device const float* bias       [[buffer(1)]],
    device uint*        ids        [[buffer(2)]],
    device float*       weights    [[buffer(3)]],
    constant uint&      E          [[buffer(4)]],
    constant uint&      topK       [[buffer(5)]],
    constant float&     routeScale [[buffer(6)]],
    constant uint&      hasBias    [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint per = (E + 31u) / 32u;
    float score[kRouterMaxPerLane];
    float prob[kRouterMaxPerLane];
    bool taken[kRouterMaxPerLane];
    for (uint j = 0; j < per; ++j) {
        const uint e = lane + 32u * j;
        taken[j] = e >= E;
        prob[j] = 0.0f;
        score[j] = -INFINITY;
        if (e < E) {
            // precise::, because the library compiles with fast math and a
            // flipped route changes which experts run, not just a rounding.
            const float p = 1.0f / (1.0f + precise::exp(-logits[e]));
            const float s = p + (hasBias != 0u ? bias[e] : 0.0f);
            prob[j] = p;
            score[j] = isnan(s) ? -INFINITY : s;
        }
    }
    float sum = 0.0f;
    for (uint k = 0; k < topK; ++k) {
        float best = -INFINITY;
        uint bestE = 0xFFFFFFFFu;
        float bestP = 0.0f;
        for (uint j = 0; j < per; ++j) {
            const uint e = lane + 32u * j;
            if (taken[j]) continue;
            if (score[j] > best || (score[j] == best && e < bestE)) {
                best = score[j];
                bestE = e;
                bestP = prob[j];
            }
        }
        const float top = simd_max(best);
        const uint win = simd_min(best == top ? bestE : 0xFFFFFFFFu);
        if (bestE == win) taken[(win - lane) / 32u] = true;
        const float p = simd_sum(bestE == win ? bestP : 0.0f);
        sum += p;
        if (lane == 0) {
            ids[k] = win;
            weights[k] = p;
        }
    }
    if (lane == 0) {
        const float scale = routeScale / (sum + 1e-20f);
        for (uint k = 0; k < topK; ++k) weights[k] *= scale;
    }
}
