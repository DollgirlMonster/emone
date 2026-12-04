#include <metal_stdlib>
using namespace metal;

// ============================================================================
// inkling2_layer — Inkling 2's layer operations that emone has no kernel for
// yet, one token at a time: the short convolution with its state, the L2 clip
// (Q, K and the relative query), the depth mix ("block attention residuals")
// and the elementwise end of the loop controller.
//
// Compiled as its own library (module "inkling2_layer"), apart from both the
// shared runtime library and the expert kernels in `inkling2.metal`, so a
// defect here stops only these kernels.
//
// Definitions in `benchmark/inkling2_layer_ref.py`, transcribed from
// llama.cpp's graph for the model; tested against `Inkling2LayerRef` and the
// `layer_ops.json` fixtures. First cut, for correctness; not tuned.
// ============================================================================

constant constexpr uint kRowsPerTG = 8;

// ---------------------------------------------------------------------------
// Short causal convolution with its state, the residual and the scale:
//   out[c] = (x[c] + sum_i window[c, i] * w[c, i]
//                  + sum_lag window[c, K-1-lag] * taps[head(c), lag])
//            / sqrt((taps ? 2 : 1) * K + 1)
// where window[c] is the last K-1 inputs (the state, oldest first) then x[c].
// Tap i = 0 of `weight` is the oldest input; lag 0 of `taps` is the newest.
// The state (float, [C, K-1]) moves on by one in place. H = 0 means no taps
// (and `taps` is not read). Grid: C threads, any threadgroup size.
// ---------------------------------------------------------------------------
[[kernel]] void inkling2_short_conv(
    device const half*   x      [[buffer(0)]],
    device float*        state  [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device const half*   taps   [[buffer(3)]],
    device half*         out    [[buffer(4)]],
    constant uint&       C      [[buffer(5)]],
    constant uint&       K      [[buffer(6)]],
    constant uint&       H      [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= C) return;
    const uint km1 = K - 1u;
    device float* hist = state + ulong(c) * km1;
    device const bfloat* w = weight + ulong(c) * K;
    const float xc = float(x[c]);
    float acc = xc * float(w[km1]);
    for (uint i = 0; i < km1; ++i) acc = fma(hist[i], float(w[i]), acc);
    if (H != 0u) {
        device const half* t = taps + ulong(c / (C / H)) * K;
        acc = fma(xc, float(t[0]), acc);
        for (uint lag = 1; lag < K; ++lag) acc = fma(hist[km1 - lag], float(t[lag]), acc);
    }
    out[c] = half((xc + acc) * precise::rsqrt(float((H != 0u ? 2u : 1u) * K + 1u)));
    for (uint i = 0; i + 1u < km1; ++i) hist[i] = hist[i + 1u];
    hist[km1 - 1u] = xc;
}

// ---------------------------------------------------------------------------
// L2 clip per row, then a multiplier (the log-scaled position on the global
// layers, else 1):  out = mult * t * v / max(|v|, t),  v = x * scale.
// `hasScale` 0 means no scale. In place is fine (out == x).
// Grid: ceil(rows / 8) threadgroups of 256 threads; one simdgroup per row.
// ---------------------------------------------------------------------------
[[kernel]] void inkling2_l2_clip(
    device const half*   x         [[buffer(0)]],
    device const bfloat* scale     [[buffer(1)]],
    device half*         out       [[buffer(2)]],
    constant uint&       rows      [[buffer(3)]],
    constant uint&       dim       [[buffer(4)]],
    constant float&      threshold [[buffer(5)]],
    constant float&      mult      [[buffer(6)]],
    constant uint&       hasScale  [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg * kRowsPerTG + sg;
    if (row >= rows) return;
    const ulong base = ulong(row) * dim;
    float ss = 0.0f;
    for (uint i = lane; i < dim; i += 32) {
        const float v = float(x[base + i]) * (hasScale != 0u ? float(scale[base + i]) : 1.0f);
        ss = fma(v, v, ss);
    }
    const float norm = precise::sqrt(simd_sum(ss));
    const float k = mult * threshold / max(norm, threshold);
    for (uint i = lane; i < dim; i += 32) {
        const float v = float(x[base + i]) * (hasScale != 0u ? float(scale[base + i]) : 1.0f);
        out[base + i] = half(v * k);
    }
}

// ---------------------------------------------------------------------------
// Depth mix ("block attention residuals") for one token:
//   n_s   = rms_norm(states[s]) (eps 1e-6, no weight)
//   p     = softmax_s(query . n_s / sqrt(dim))
//   out   = sum_s p_s * n_s
// `states` is half [S, dim], contiguous: the earlier block outputs and the
// current stream, in any order. `queries` is float [Q, dim], used as stored.
// Grid: Q threadgroups of 256 threads. Needs S <= 16.
// ---------------------------------------------------------------------------
constant constexpr uint kMixMaxStates = 16;
constant constexpr uint kMixThreads = 256;
constant constexpr uint kMixSimdgroups = kMixThreads / 32;

[[kernel]] void inkling2_depth_mix(
    device const half*  states  [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device half*        out     [[buffer(2)]],
    constant uint&      S       [[buffer(3)]],
    constant uint&      dim     [[buffer(4)]],
    uint q    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part_ss[kMixSimdgroups][kMixMaxStates];
    threadgroup float part_dot[kMixSimdgroups][kMixMaxStates];
    device const float* query = queries + ulong(q) * dim;

    float ss[kMixMaxStates];
    float dot[kMixMaxStates];
    for (uint s = 0; s < S; ++s) { ss[s] = 0.0f; dot[s] = 0.0f; }
    for (uint i = tid; i < dim; i += kMixThreads) {
        const float qv = query[i];
        for (uint s = 0; s < S; ++s) {
            const float v = float(states[ulong(s) * dim + i]);
            ss[s] = fma(v, v, ss[s]);
            dot[s] = fma(v, qv, dot[s]);
        }
    }
    for (uint s = 0; s < S; ++s) {
        const float a = simd_sum(ss[s]);
        const float b = simd_sum(dot[s]);
        if (lane == 0) { part_ss[sg][s] = a; part_dot[sg][s] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every thread forms the S weights itself: S is small, and it saves a
    // second barrier.
    float coef[kMixMaxStates];
    float top = -INFINITY;
    const float inv_sqrt_dim = precise::rsqrt(float(dim));
    for (uint s = 0; s < S; ++s) {
        float tss = 0.0f;
        float td = 0.0f;
        for (uint g = 0; g < kMixSimdgroups; ++g) { tss += part_ss[g][s]; td += part_dot[g][s]; }
        const float rinv = precise::rsqrt(tss / float(dim) + 1e-6f);
        ss[s] = rinv;
        coef[s] = td * rinv * inv_sqrt_dim;
        top = max(top, coef[s]);
    }
    float sum = 0.0f;
    for (uint s = 0; s < S; ++s) {
        coef[s] = precise::exp(coef[s] - top);
        sum += coef[s];
    }
    for (uint s = 0; s < S; ++s) coef[s] *= ss[s] / sum;
    for (uint i = tid; i < dim; i += kMixThreads) {
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s) acc = fma(coef[s], float(states[ulong(s) * dim + i]), acc);
        out[ulong(q) * dim + i] = half(acc);
    }
}

// ---------------------------------------------------------------------------
// The elementwise end of the loop controller:
//   out = cur - tanh(forget_pre) * cur + tanh(gain_pre) * message
// gain_pre and forget_pre are the controller's two projections of
// down @ [rms(cur); rms(message)], done with the BF16 GEMV.
// Grid: n threads.
// ---------------------------------------------------------------------------
[[kernel]] void inkling2_loop_combine(
    device const half* cur        [[buffer(0)]],
    device const half* message    [[buffer(1)]],
    device const half* gain_pre   [[buffer(2)]],
    device const half* forget_pre [[buffer(3)]],
    device half*       out        [[buffer(4)]],
    constant uint&     n          [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const float c = float(cur[i]);
    const float f = precise::tanh(float(forget_pre[i]));
    const float g = precise::tanh(float(gain_pre[i]));
    out[i] = half(c - f * c + g * float(message[i]));
}
