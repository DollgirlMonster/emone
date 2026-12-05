#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Speculative block decoding (DFlash): the target-side feature capture and
// the block drafter's kernels. This module is compiled on its own
// (`MetalContext.moduleLibrary(module: "speculative")`) by the speculative
// loop only, so nothing here can affect an ordinary decode or prefill.

// Fast math is on, so "minus infinity" is a large finite sentinel.
constant constexpr float kDraftNegative = -1.0e30f;

// ----------------------------------------------------------------------------
// Feature capture: `rows` rows of the target's residual (`src`, [rows, D]
// fp16) into the drafter's feature buffer, row r landing at
// dst[(dstRow + r) * dstStride + dstColumn ...]. One feature row is the
// residual after each of the drafter's target layers, concatenated.
// ----------------------------------------------------------------------------
kernel void spec_capture_rows(
    device const half* src       [[buffer(0)]],
    device half*       dst       [[buffer(1)]],
    constant uint&     D         [[buffer(2)]],
    constant uint&     rows      [[buffer(3)]],
    constant uint&     dstStride [[buffer(4)]],
    constant uint&     dstColumn [[buffer(5)]],
    constant uint&     dstRow    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= D || r >= rows) return;
    dst[(dstRow + r) * dstStride + dstColumn + i] = src[r * D + i];
}

// ----------------------------------------------------------------------------
// The drafter's linear layers: Y[M, N] = X[M, K] * W[N, K]^T (+ R), with W the
// checkpoint's own bf16, X and Y fp16, products and sums in fp32 on the
// simdgroup matrix units. A threadgroup of four simdgroups owns a 16 x 64
// tile of Y: each K step stages X[16, 32] and W[64, 32] in threadgroup memory
// (as float), and each simdgroup multiplies its 16 x 16 quarter from there, so
// every weight is read from memory once per 16 rows of X. K must be a multiple
// of 32 and each row stride of X a multiple of 4; M and N may be anything.
// ----------------------------------------------------------------------------
constant constexpr uint kGemmTileM = 16;
constant constexpr uint kGemmTileN = 64;
constant constexpr uint kGemmTileK = 32;
constant constexpr uint kGemmLdk = kGemmTileK + 4;   // padded staging row
constant constexpr uint kGemmLdc = kGemmTileN + 4;
constant constexpr uint kGemmThreads = 128;

static inline float4 dflash_bf16x4(device const ushort* p) {
    const ushort4 u = *reinterpret_cast<device const ushort4*>(p);
    return float4(
        as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
        as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}

kernel void dflash_gemm_bf16(
    device const ushort* W       [[buffer(0)]],   // [N, K] bf16 bits
    device const half*   X       [[buffer(1)]],   // [M, xStride]
    device half*         Y       [[buffer(2)]],   // [M, yStride]
    device const half*   R       [[buffer(3)]],   // residual, [M, yStride]
    constant uint&       N       [[buffer(4)]],
    constant uint&       K       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    constant uint&       xStride [[buffer(7)]],
    constant uint&       yStride [[buffer(8)]],
    constant uint&       addResidual [[buffer(9)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float xs[kGemmTileM * kGemmLdk];
    threadgroup float ws[kGemmTileN * kGemmLdk];
    const uint n0 = tg.x * kGemmTileN;
    const uint m0 = tg.y * kGemmTileM;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Staging assignments: X is 16 x 32 (four values a thread), W 64 x 32
    // (sixteen a thread). Rows past M or N stage zeros.
    const uint xr = tid / 8u;
    const uint xc = (tid % 8u) * 4u;
    const uint wr = tid / 2u;
    const uint wc = (tid % 2u) * 16u;
    const bool xLive = m0 + xr < M;
    const bool wLive = n0 + wr < N;
    device const half* xRow = X + (xLive ? (m0 + xr) * xStride : 0u);
    device const ushort* wRow = W + (wLive ? (n0 + wr) * K : 0u);

    for (uint k0 = 0; k0 < K; k0 += kGemmTileK) {
        const float4 xv = xLive
            ? float4(*reinterpret_cast<device const half4*>(xRow + k0 + xc))
            : float4(0.0f);
        threadgroup float* xDst = xs + xr * kGemmLdk + xc;
        xDst[0] = xv.x; xDst[1] = xv.y; xDst[2] = xv.z; xDst[3] = xv.w;
        threadgroup float* wDst = ws + wr * kGemmLdk + wc;
        for (uint i = 0; i < 16u; i += 4u) {
            const float4 wv = wLive ? dflash_bf16x4(wRow + k0 + wc + i) : float4(0.0f);
            wDst[i] = wv.x; wDst[i + 1] = wv.y; wDst[i + 2] = wv.z; wDst[i + 3] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Simdgroup sg owns columns n0 + 16 sg ... + 15. B is W's tile read
        // transposed, so B[k][n] = W[n][k].
        threadgroup const float* wTile = ws + sg * 16u * kGemmLdk;
        for (uint kk = 0; kk < kGemmTileK; kk += 8u) {
            simdgroup_float8x8 a0;
            simdgroup_float8x8 a1;
            simdgroup_float8x8 b0;
            simdgroup_float8x8 b1;
            simdgroup_load(a0, xs + kk, kGemmLdk);
            simdgroup_load(a1, xs + 8u * kGemmLdk + kk, kGemmLdk);
            simdgroup_load(b0, wTile + kk, kGemmLdk, ulong2(0, 0), true);
            simdgroup_load(b1, wTile + 8u * kGemmLdk + kk, kGemmLdk, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The tile through threadgroup memory (the W staging is free now), then
    // out with the residual, bounded by M and N.
    threadgroup float* cs = ws;
    simdgroup_store(c00, cs + sg * 16u, kGemmLdc);
    simdgroup_store(c01, cs + sg * 16u + 8u, kGemmLdc);
    simdgroup_store(c10, cs + 8u * kGemmLdc + sg * 16u, kGemmLdc);
    simdgroup_store(c11, cs + 8u * kGemmLdc + sg * 16u + 8u, kGemmLdc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kGemmTileM * kGemmTileN; i += kGemmThreads) {
        const uint r = i / kGemmTileN;
        const uint c = i % kGemmTileN;
        const uint row = m0 + r;
        const uint col = n0 + c;
        if (row < M && col < N) {
            float y = cs[r * kGemmLdc + c];
            if (addResidual != 0u) y += float(R[row * yStride + col]);
            Y[row * yStride + col] = half(y);
        }
    }
}

// ----------------------------------------------------------------------------
// RMSNorm of each row with a bf16 weight: y = x / rms(x) * w. One 256-thread
// threadgroup per row.
// ----------------------------------------------------------------------------
kernel void dflash_rmsnorm_rows(
    device const half*   X       [[buffer(0)]],
    device const ushort* weight  [[buffer(1)]],
    device half*         Y       [[buffer(2)]],
    constant uint&       D       [[buffer(3)]],
    constant uint&       xStride [[buffer(4)]],
    constant uint&       yStride [[buffer(5)]],
    constant float&      eps     [[buffer(6)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[8];
    device const half* x = X + row * xStride;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        const float v = float(x[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < 8u; ++s) total += partial[s];
    const float scale = rsqrt(total / float(D) + eps);
    device half* y = Y + row * yStride;
    for (uint i = tid; i < D; i += 256u) {
        const float w = as_type<float>(uint(weight[i]) << 16);
        y[i] = half(float(x[i]) * scale * w);
    }
}

// ----------------------------------------------------------------------------
// Per-head RMSNorm (bf16 weight) then NeoX rotate-half RoPE, in place, for a
// head width of 128: one simdgroup per (row, head), four dims per lane, the
// rotation partner of lane l's dims in lane l ^ 16. `cosSin` holds, per row,
// 64 cosines then 64 sines (computed on the host in double precision).
// ----------------------------------------------------------------------------
kernel void dflash_head_norm_rope(
    device half*         X       [[buffer(0)]],   // [M, xStride], heads of 128
    device const ushort* weight  [[buffer(1)]],   // [128] bf16
    device const float*  cosSin  [[buffer(2)]],   // [M, 128]
    constant uint&       heads   [[buffer(3)]],
    constant uint&       xStride [[buffer(4)]],
    constant float&      eps     [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],  // (head, row)
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint head = tg.x;
    const uint row = tg.y;
    if (head >= heads) return;
    device half* x = X + row * xStride + head * 128u;
    const uint d0 = lane * 4u;
    float4 v = float4(*reinterpret_cast<device const half4*>(x + d0));
    const float scale = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps);
    float4 w = float4(
        as_type<float>(uint(weight[d0]) << 16), as_type<float>(uint(weight[d0 + 1]) << 16),
        as_type<float>(uint(weight[d0 + 2]) << 16), as_type<float>(uint(weight[d0 + 3]) << 16));
    v = v * scale * w;
    const float4 partner = simd_shuffle_xor(v, ushort(16));
    const uint i0 = d0 & 63u;
    device const float* cs = cosSin + row * 128u;
    const float4 c = float4(cs[i0], cs[i0 + 1], cs[i0 + 2], cs[i0 + 3]);
    const float4 s = float4(cs[64 + i0], cs[64 + i0 + 1], cs[64 + i0 + 2], cs[64 + i0 + 3]);
    // First half: x1 c - x2 s; second half: x2 c + x1 s (x1 the first-half
    // value, x2 the second-half one).
    const float4 out = lane < 16u ? v * c - partner * s : v * c + partner * s;
    *reinterpret_cast<device half4*>(x + d0) = half4(out);
}

// ----------------------------------------------------------------------------
// Block attention: query row r (position ctx + r) over keys 0 ..< ctx + M,
// whose K and V rows sit contiguously in the layer's cache (the block's own
// rows written just past the context). Visible: not (causal and key after
// the query), and within `window` when one is set (both directions when not
// causal), as the reference's masks. Head width 128. One threadgroup of eight
// simdgroups per (head, row); keys interleave across simdgroups, each with
// its own online softmax, merged at the end.
// ----------------------------------------------------------------------------
kernel void dflash_block_attention(
    device const half* Q        [[buffer(0)]],   // [M, heads * 128]
    device const half* Kc       [[buffer(1)]],   // [keys, kvHeads * 128]
    device const half* Vc       [[buffer(2)]],
    device half*       O        [[buffer(3)]],   // [M, heads * 128]
    constant uint&     heads    [[buffer(4)]],
    constant uint&     kvHeads  [[buffer(5)]],
    constant uint&     ctx      [[buffer(6)]],
    constant uint&     M        [[buffer(7)]],
    constant uint&     causal   [[buffer(8)]],
    constant uint&     window   [[buffer(9)]],   // 0: none
    constant float&    scale    [[buffer(10)]],
    uint2 tg   [[threadgroup_position_in_grid]],  // (head, row)
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tm[8];
    threadgroup float tl[8];
    threadgroup float to[8][128];
    const uint head = tg.x;
    const uint row = tg.y;
    const uint kvHead = head / (heads / kvHeads);
    const uint d0 = lane * 4u;
    const uint qStride = heads * 128u;
    const uint kvStride = kvHeads * 128u;
    const float4 q = float4(
        *reinterpret_cast<device const half4*>(Q + row * qStride + head * 128u + d0)) * scale;
    const int qp = int(ctx + row);
    const uint keys = ctx + M;

    float m = kDraftNegative;
    float l = 0.0f;
    float4 o = float4(0.0f);
    for (uint key = sg; key < keys; key += 8u) {
        const int kp = int(key);
        bool visible = !(causal != 0u && kp > qp);
        if (window != 0u) {
            if (qp - kp >= int(window)) visible = false;
            if (causal == 0u && kp - qp >= int(window)) visible = false;
        }
        if (!visible) continue;
        const float4 k = float4(
            *reinterpret_cast<device const half4*>(Kc + key * kvStride + kvHead * 128u + d0));
        const float score = simd_sum(dot(q, k));
        const float4 v = float4(
            *reinterpret_cast<device const half4*>(Vc + key * kvStride + kvHead * 128u + d0));
        const float mNew = max(m, score);
        const float alpha = exp(m - mNew);
        const float p = exp(score - mNew);
        l = l * alpha + p;
        o = o * alpha + p * v;
        m = mNew;
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    to[sg][d0] = o.x;
    to[sg][d0 + 1] = o.y;
    to[sg][d0 + 2] = o.z;
    to[sg][d0 + 3] = o.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    float best = kDraftNegative;
    for (uint s = 0; s < 8u; ++s) best = max(best, tm[s]);
    float total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < 8u; ++s) {
        if (tl[s] == 0.0f) continue;
        const float f = exp(tm[s] - best);
        total += tl[s] * f;
        acc += f * float4(to[s][d0], to[s][d0 + 1], to[s][d0 + 2], to[s][d0 + 3]);
    }
    const float4 out = total > 0.0f ? acc / total : float4(0.0f);
    *reinterpret_cast<device half4*>(O + row * qStride + head * 128u + d0) = half4(out);
}

// ----------------------------------------------------------------------------
// act = silu(gate) * up, elementwise over [M, F].
// ----------------------------------------------------------------------------
kernel void dflash_swiglu(
    device const half* gate  [[buffer(0)]],
    device const half* up    [[buffer(1)]],
    device half*       act   [[buffer(2)]],
    constant uint&     count [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= count) return;
    const float g = float(gate[i]);
    act[i] = half(g / (1.0f + exp(-g)) * float(up[i]));
}

// ----------------------------------------------------------------------------
// Each row's argmax over the first `vocab` logits (lowest id on a tie) and its
// softmax probability. One threadgroup of up to 1024 threads per row.
// ----------------------------------------------------------------------------
kernel void dflash_top1(
    device const half* logits  [[buffer(0)]],   // [M, stride]
    device uint*       ids     [[buffer(1)]],
    device float*      probs   [[buffer(2)]],
    constant uint&     vocab   [[buffer(3)]],
    constant uint&     stride  [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float tv[32];
    threadgroup uint ti[32];
    threadgroup float ts[32];
    const uint groups = (tcount + 31u) / 32u;
    device const half* x = logits + row * stride;
    float best = kDraftNegative;
    uint bestId = 0xffffffffu;
    for (uint i = tid; i < vocab; i += tcount) {
        const float v = float(x[i]);
        if (v > best) { best = v; bestId = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(best, off);
        const uint oi = simd_shuffle_xor(bestId, off);
        if (ov > best || (ov == best && oi < bestId)) { best = ov; bestId = oi; }
    }
    if (lane == 0) { tv[sg] = best; ti[sg] = bestId; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = kDraftNegative;
    uint topId = 0xffffffffu;
    for (uint s = 0; s < groups; ++s) {
        if (tv[s] > top || (tv[s] == top && ti[s] < topId)) { top = tv[s]; topId = ti[s]; }
    }
    float sum = 0.0f;
    for (uint i = tid; i < vocab; i += tcount) sum += exp(float(x[i]) - top);
    sum = simd_sum(sum);
    if (lane == 0) ts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < groups; ++s) total += ts[s];
        ids[row] = topId;
        probs[row] = 1.0f / total;
    }
}
