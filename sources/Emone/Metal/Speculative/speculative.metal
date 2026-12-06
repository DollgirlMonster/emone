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
//
// A block has at most 16 rows, so a projection is only N / 64 threadgroups
// (32 for a 2048-wide output), each walking all of K with two barriers a
// step: too few to keep the GPU's loads in flight. Split-K cuts K into
// `splits` ranges, one threadgroup each (grid z), writing fp32 partial tiles;
// a second kernel sums them in split order, adds the residual and rounds once.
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

/// One 16 x 64 tile of X[m0 ..][kBegin ..< kEnd] * W[n0 ..][kBegin ..< kEnd]^T,
/// left in `ws` (row stride kGemmLdc) for the caller to write out.
static inline void dflash_gemm_tile(
    device const ushort* W, device const half* X, uint N, uint M, uint K, uint xStride,
    uint n0, uint m0, uint kBegin, uint kEnd, uint tid, uint sg,
    threadgroup float* xs, threadgroup float* ws
) {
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

    for (uint k0 = kBegin; k0 < kEnd; k0 += kGemmTileK) {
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

    // The tile through threadgroup memory (the W staging is free now).
    simdgroup_store(c00, ws + sg * 16u, kGemmLdc);
    simdgroup_store(c01, ws + sg * 16u + 8u, kGemmLdc);
    simdgroup_store(c10, ws + 8u * kGemmLdc + sg * 16u, kGemmLdc);
    simdgroup_store(c11, ws + 8u * kGemmLdc + sg * 16u + 8u, kGemmLdc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    dflash_gemm_tile(W, X, N, M, K, xStride, n0, m0, 0u, K, tid, sg, xs, ws);
    // Out with the residual, bounded by M and N.
    for (uint i = tid; i < kGemmTileM * kGemmTileN; i += kGemmThreads) {
        const uint r = i / kGemmTileN;
        const uint c = i % kGemmTileN;
        const uint row = m0 + r;
        const uint col = n0 + c;
        if (row < M && col < N) {
            float y = ws[r * kGemmLdc + c];
            if (addResidual != 0u) y += float(R[row * yStride + col]);
            Y[row * yStride + col] = half(y);
        }
    }
}

/// Split `tg.z` of a split-K product: K range [z * kPerSplit, + kPerSplit),
/// its fp32 partial tile into P[z][M][N].
kernel void dflash_gemm_bf16_splitk(
    device const ushort* W         [[buffer(0)]],   // [N, K] bf16 bits
    device const half*   X         [[buffer(1)]],   // [M, xStride]
    device float*        P         [[buffer(2)]],   // [splits, M, N]
    constant uint&       N         [[buffer(4)]],
    constant uint&       K         [[buffer(5)]],
    constant uint&       M         [[buffer(6)]],
    constant uint&       xStride   [[buffer(7)]],
    constant uint&       kPerSplit [[buffer(8)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float xs[kGemmTileM * kGemmLdk];
    threadgroup float ws[kGemmTileN * kGemmLdk];
    const uint n0 = tg.x * kGemmTileN;
    const uint m0 = tg.y * kGemmTileM;
    const uint kBegin = tg.z * kPerSplit;
    const uint kEnd = min(K, kBegin + kPerSplit);
    dflash_gemm_tile(W, X, N, M, K, xStride, n0, m0, kBegin, kEnd, tid, sg, xs, ws);
    device float* part = P + tg.z * M * N;
    for (uint i = tid; i < kGemmTileM * kGemmTileN; i += kGemmThreads) {
        const uint r = i / kGemmTileN;
        const uint c = i % kGemmTileN;
        const uint row = m0 + r;
        const uint col = n0 + c;
        if (row < M && col < N) part[row * N + col] = ws[r * kGemmLdc + c];
    }
}

/// Y[m, n] = sum over splits of P[s][m][n] (in split order) (+ R), one
/// thread per output.
kernel void dflash_splitk_reduce(
    device const float* P           [[buffer(0)]],   // [splits, M, N]
    device half*        Y           [[buffer(1)]],   // [M, yStride]
    device const half*  R           [[buffer(2)]],   // residual, [M, yStride]
    constant uint&      N           [[buffer(3)]],
    constant uint&      M           [[buffer(4)]],
    constant uint&      yStride     [[buffer(5)]],
    constant uint&      splits      [[buffer(6)]],
    constant uint&      addResidual [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= N || row >= M) return;
    float y = 0.0f;
    for (uint s = 0; s < splits; ++s) y += P[(s * M + row) * N + col];
    if (addResidual != 0u) y += float(R[row * yStride + col]);
    Y[row * yStride + col] = half(y);
}

// ----------------------------------------------------------------------------
// The same product for a block (M <= 16) with W streamed from memory straight
// into simdgroup fragments, no threadgroup staging and no barrier per step,
// so many loads stay in flight. It computes Y^T = W X^T: each 8-row slice of
// W is an A fragment and X^T the B fragments. In a 32-wide K step a lane loads
// eight consecutive bf16 of one W row (16 bytes) and eight halves of each of
// four X rows; the fragments take K in a fixed permutation, the same on both
// sides, so every product still sums each k once, in another order:
//
//   step s, fragment column (A) or row (B) 2p + e  ->  k = k0 + 8p + 2s + e
//
// A threadgroup owns 32 output columns; its eight simdgroups take eight K
// slices and their tiles are summed in slice order (deterministic), with the
// residual, into Y. K and N must be multiples of 32, each row stride of X a
// multiple of 8 and X 16-byte aligned; rows of X past M read as zero.
// ----------------------------------------------------------------------------
constant constexpr uint kSkinnyCols = 32;
constant constexpr uint kSkinnyFrags = kSkinnyCols / 8;
constant constexpr uint kSkinnySlices = 8;
constant constexpr uint kSkinnyRows = 16;

kernel void dflash_gemm_bf16_skinny(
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
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tiles[kSkinnySlices * kSkinnyRows * kSkinnyCols];
    const uint n0 = tg * kSkinnyCols;
    // This lane's (row, column) in an 8 x 8 fragment: elements 0 and 1 are
    // (fm, fn) and (fm, fn + 1).
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    const uint chunks = K / 32u;
    const uint per = (chunks + kSkinnySlices - 1u) / kSkinnySlices;
    const uint cBegin = min(chunks, sg * per);
    const uint cEnd = min(chunks, cBegin + per);

    // A: W row n0 + 8 f + fm, columns 2p + e with p = fn / 2 -> k0 + 4 fn + 2 s + e.
    device const ushort* wRow = W + ulong(n0 + fm) * K + 4u * fn;
    // B: fragment row fm -> k0 + 4 (fm & ~1) + 2 s + (fm & 1), for X rows
    // fn + e (first eight rows) and 8 + fn + e (second eight).
    const uint xk = 4u * (fm & ~1u);
    const uint xe = fm & 1u;
    device const half* xRows[2][2];
    bool xLive[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < 2u; ++e) {
            const uint m = 8u * h + fn + e;
            xLive[h][e] = m < M;
            xRows[h][e] = X + (xLive[h][e] ? m * xStride : 0u) + xk;
        }
    }

    simdgroup_float8x8 acc[kSkinnyFrags][2];
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < kSkinnyFrags; ++f) {
        acc[f][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[f][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint4 w[kSkinnyFrags];
    if (cBegin < cEnd) {
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) {
            w[f] = *reinterpret_cast<device const uint4*>(
                wRow + ulong(8u * f) * K + cBegin * 32u);
        }
    }
    for (uint c = cBegin; c < cEnd; ++c) {
        const uint k0 = c * 32u;
        // The next step's weights are in flight while this one multiplies.
        uint4 wNext[kSkinnyFrags];
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) {
            wNext[f] = c + 1u < cEnd
                ? *reinterpret_cast<device const uint4*>(wRow + ulong(8u * f) * K + k0 + 32u)
                : uint4(0u);
        }
        // Of each X row's eight values the lane keeps elements xe, 2 + xe,
        // 4 + xe and 6 + xe: element s for step s.
        float4 xv[2][2];
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2u; ++e) {
                float4 lo = float4(0.0f);
                float4 hi = float4(0.0f);
                if (xLive[h][e]) {
                    lo = float4(*reinterpret_cast<device const half4*>(xRows[h][e] + k0));
                    hi = float4(*reinterpret_cast<device const half4*>(xRows[h][e] + k0 + 4u));
                }
                xv[h][e] = xe == 0u ? float4(lo.x, lo.z, hi.x, hi.z)
                                    : float4(lo.y, lo.w, hi.y, hi.w);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < 4u; ++s) {
            simdgroup_float8x8 b[2];
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                b[h].thread_elements()[0] = xv[h][0][s];
                b[h].thread_elements()[1] = xv[h][1][s];
            }
            _Pragma("clang loop unroll(full)")
            for (uint f = 0; f < kSkinnyFrags; ++f) {
                const uint u = w[f][s];
                simdgroup_float8x8 a;
                a.thread_elements()[0] = as_type<float>(u << 16);
                a.thread_elements()[1] = as_type<float>(u & 0xFFFF0000u);
                simdgroup_multiply_accumulate(acc[f][0], a, b[0], acc[f][0]);
                simdgroup_multiply_accumulate(acc[f][1], a, b[1], acc[f][1]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) w[f] = wNext[f];
    }

    // acc[f][h] holds Y^T: (fm, fn + e) is column n0 + 8 f + fm of row
    // 8 h + fn + e. Each slice's tile as [row][column], then the sum.
    threadgroup float* mine = tiles + sg * (kSkinnyRows * kSkinnyCols);
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < kSkinnyFrags; ++f) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            const uint col = 8u * f + fm;
            const uint row = 8u * h + fn;
            mine[row * kSkinnyCols + col] = acc[f][h].thread_elements()[0];
            mine[(row + 1u) * kSkinnyCols + col] = acc[f][h].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kSkinnyRows * kSkinnyCols; i += kSkinnySlices * 32u) {
        const uint row = i / kSkinnyCols;
        if (row >= M) continue;
        float y = 0.0f;
        for (uint t = 0; t < kSkinnySlices; ++t) y += tiles[t * (kSkinnyRows * kSkinnyCols) + i];
        const uint n = n0 + i % kSkinnyCols;
        if (addResidual != 0u) y += float(R[row * yStride + n]);
        Y[row * yStride + n] = half(y);
    }
}

// ----------------------------------------------------------------------------
// Variants of dflash_gemm_bf16_skinny, which EmoneBench's `drafter_gemm` times
// against it at the drafter's shapes (the runtime runs none of them):
//
//   FRAGS   8-column fragments of output a threadgroup owns (4: 32 columns)
//   SLICES  simdgroups a threadgroup, each over its own range of K
//   MODE    0 the product. 1 to 3 take something away, for timing only, and
//           their output means nothing: 1 never reads X (constants instead),
//           2 reads W from the slice's first step at every step (so it stays
//           in cache), 3 multiplies nothing (the loaded values are summed)
//   PACKED  W in the packed layout (`DFlashSkinnyLayout`): each 32-wide K step
//           of each 8-row slice of W is one 512-byte run in lane order, so a
//           simdgroup's load is one contiguous run and a slice's steps follow
//           one another
//   XMODE   how X arrives: 0 the step's halves read in the step (as the
//           runtime kernel does); 1 the same, read a step ahead with the
//           weights; 2 X prepped (`dflash_skinny_prep_x`: each lane's sixteen
//           values a step as floats, in fragment order), read in the step;
//           3 prepped, read a step ahead
//
// <4, 8, 0, false, 0> is dflash_gemm_bf16_skinny's arithmetic exactly, and so
// is any XMODE at the same FRAGS and SLICES: PACKED and XMODE move only where
// a lane's values come from and when, FRAGS only how many columns share the
// loop. SLICES changes how K is cut, so the rounding.
// ----------------------------------------------------------------------------
template <bool PACKED>
static inline device const uint4* dflash_skinny_weights(
    device const ushort* W, uint K, uint chunks, uint n0, uint f, uint fm, uint fn,
    uint lane, uint c
) {
    if (PACKED) {
        const ulong block = ulong(n0 / 8u + f) * chunks + c;
        return reinterpret_cast<device const uint4*>(W + (block * 32u + lane) * 8u);
    }
    return reinterpret_cast<device const uint4*>(
        W + ulong(n0 + 8u * f + fm) * K + 32u * c + 4u * fn);
}

/// X `[M, xStride]` fp16 in the prepped variants' layout, `[K / 32][32][16]`
/// floats: for step c and lane, entry 4 s + 2 h + e is the B element e of the
/// lane's fragment h at sub-step s, X[8 h + fn + e][32 c + 4 (fm & ~1) + 2 s +
/// (fm & 1)], zero for rows past M. One thread an entry, 16 K in all.
kernel void dflash_skinny_prep_x(
    device const half* X       [[buffer(0)]],
    device float*      P       [[buffer(1)]],
    constant uint&     K       [[buffer(2)]],
    constant uint&     M       [[buffer(3)]],
    constant uint&     xStride [[buffer(4)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= K * 16u) return;
    const uint c = t / 512u;
    const uint lane = (t / 16u) % 32u;
    const uint i = t % 16u;
    const uint s = i / 4u;
    const uint h = (i / 2u) % 2u;
    const uint e = i % 2u;
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint row = 8u * h + fn + e;
    const uint k = 32u * c + 4u * (fm & ~1u) + 2u * s + (fm & 1u);
    P[t] = row < M ? float(X[row * xStride + k]) : 0.0f;
}

template <uint FRAGS, uint SLICES, uint MODE, bool PACKED, uint XMODE>
[[kernel]] void dflash_skinny_variant(
    device const ushort* W       [[buffer(0)]],   // [N, K] bf16 bits (or packed)
    device const half*   X       [[buffer(1)]],   // [M, xStride], or prepped floats
    device half*         Y       [[buffer(2)]],   // [M, yStride]
    device const half*   R       [[buffer(3)]],   // residual, [M, yStride]
    constant uint&       N       [[buffer(4)]],
    constant uint&       K       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    constant uint&       xStride [[buffer(7)]],
    constant uint&       yStride [[buffer(8)]],
    constant uint&       addResidual [[buffer(9)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tiles[SLICES * kSkinnyRows * FRAGS * 8u];
    const uint n0 = tg * (FRAGS * 8u);
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool raw = XMODE < 2u;
    const bool ahead = XMODE == 1u || XMODE == 3u;

    const uint chunks = K / 32u;
    const uint per = (chunks + SLICES - 1u) / SLICES;
    const uint cBegin = min(chunks, sg * per);
    const uint cEnd = min(chunks, cBegin + per);
    // MODE 2 reads step cBegin's weights at every step: `moving` is 0 at run
    // time, which the compiler cannot know, so the loads stay in the loop.
    const uint moving = MODE == 2u ? (M > 65536u ? 1u : 0u) : 1u;

    const uint xk = 4u * (fm & ~1u);
    const uint xe = fm & 1u;
    device const half* xRows[2][2];
    bool xLive[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < 2u; ++e) {
            const uint m = 8u * h + fn + e;
            xLive[h][e] = m < M;
            xRows[h][e] = X + (xLive[h][e] ? m * xStride : 0u) + xk;
        }
    }
    // Prepped: step c's four float4 at xPrep + 128 c.
    device const float4* xPrep = reinterpret_cast<device const float4*>(X) + lane * 4u;

    simdgroup_float8x8 acc[FRAGS][2];
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < FRAGS; ++f) {
        acc[f][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[f][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float sink = 0.0f;

    // The step's X: raw halves (XMODE 0, 1) or prepped floats (2, 3).
    half4 xLo[2][2];
    half4 xHi[2][2];
    float4 xPre[4];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < 2u; ++e) {
            xLo[h][e] = half4(0.0h);
            xHi[h][e] = half4(0.0h);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < 4u; ++s) xPre[s] = float4(0.0f);

    uint4 w[FRAGS];
    if (cBegin < cEnd) {
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < FRAGS; ++f) {
            w[f] = *dflash_skinny_weights<PACKED>(W, K, chunks, n0, f, fm, fn, lane, cBegin);
        }
        if (ahead && raw) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 2u; ++e) {
                    if (xLive[h][e]) {
                        device const half* p = xRows[h][e] + cBegin * 32u;
                        xLo[h][e] = *reinterpret_cast<device const half4*>(p);
                        xHi[h][e] = *reinterpret_cast<device const half4*>(p + 4u);
                    }
                }
            }
        }
        if (ahead && !raw) {
            _Pragma("clang loop unroll(full)")
            for (uint s = 0; s < 4u; ++s) xPre[s] = xPrep[cBegin * 128u + s];
        }
    }
    for (uint c = cBegin; c < cEnd; ++c) {
        const bool more = c + 1u < cEnd;
        const uint next = cBegin + (c + 1u - cBegin) * moving;
        uint4 wNext[FRAGS];
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < FRAGS; ++f) {
            wNext[f] = more
                ? *dflash_skinny_weights<PACKED>(W, K, chunks, n0, f, fm, fn, lane, next)
                : uint4(0u);
        }
        // X a step ahead (XMODE 1, 3), or this step's now (0, 2).
        half4 nLo[2][2];
        half4 nHi[2][2];
        float4 nPre[4];
        const uint xStep = ahead ? c + 1u : c;
        const bool xWanted = ahead ? more : true;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2u; ++e) {
                nLo[h][e] = half4(0.0h);
                nHi[h][e] = half4(0.0h);
                if (raw && MODE != 1u && xWanted && xLive[h][e]) {
                    device const half* p = xRows[h][e] + xStep * 32u;
                    nLo[h][e] = *reinterpret_cast<device const half4*>(p);
                    nHi[h][e] = *reinterpret_cast<device const half4*>(p + 4u);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < 4u; ++s) {
            nPre[s] = !raw && xWanted ? xPrep[xStep * 128u + s] : float4(0.0f);
        }
        if (!ahead) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 2u; ++e) {
                    xLo[h][e] = nLo[h][e];
                    xHi[h][e] = nHi[h][e];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint s = 0; s < 4u; ++s) xPre[s] = nPre[s];
        }
        // Of each raw X row's eight values the lane keeps elements xe,
        // 2 + xe, 4 + xe and 6 + xe: element s for sub-step s.
        float4 xv[2][2];
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2u; ++e) {
                float4 lo = float4(xLo[h][e]);
                float4 hi = float4(xHi[h][e]);
                if (MODE == 1u) {
                    lo = float4(float(lane), float(h), float(e), 1.0f);
                    hi = lo;
                }
                xv[h][e] = xe == 0u ? float4(lo.x, lo.z, hi.x, hi.z)
                                    : float4(lo.y, lo.w, hi.y, hi.w);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < 4u; ++s) {
            simdgroup_float8x8 b[2];
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                b[h].thread_elements()[0] = raw ? xv[h][0][s] : xPre[s][2u * h];
                b[h].thread_elements()[1] = raw ? xv[h][1][s] : xPre[s][2u * h + 1u];
            }
            _Pragma("clang loop unroll(full)")
            for (uint f = 0; f < FRAGS; ++f) {
                const uint u = w[f][s];
                simdgroup_float8x8 a;
                a.thread_elements()[0] = as_type<float>(u << 16);
                a.thread_elements()[1] = as_type<float>(u & 0xFFFF0000u);
                if (MODE == 3u) {
                    sink += a.thread_elements()[0] + a.thread_elements()[1]
                        + b[0].thread_elements()[0] + b[1].thread_elements()[1];
                } else {
                    simdgroup_multiply_accumulate(acc[f][0], a, b[0], acc[f][0]);
                    simdgroup_multiply_accumulate(acc[f][1], a, b[1], acc[f][1]);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < FRAGS; ++f) w[f] = wNext[f];
        if (ahead) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 2u; ++e) {
                    xLo[h][e] = nLo[h][e];
                    xHi[h][e] = nHi[h][e];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint s = 0; s < 4u; ++s) xPre[s] = nPre[s];
        }
    }

    threadgroup float* mine = tiles + sg * (kSkinnyRows * FRAGS * 8u);
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < FRAGS; ++f) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            const uint col = 8u * f + fm;
            const uint row = 8u * h + fn;
            float first = acc[f][h].thread_elements()[0];
            if (MODE == 3u) first += sink;
            mine[row * (FRAGS * 8u) + col] = first;
            mine[(row + 1u) * (FRAGS * 8u) + col] = acc[f][h].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kSkinnyRows * FRAGS * 8u; i += SLICES * 32u) {
        const uint row = i / (FRAGS * 8u);
        if (row >= M) continue;
        float y = 0.0f;
        for (uint t = 0; t < SLICES; ++t) y += tiles[t * (kSkinnyRows * FRAGS * 8u) + i];
        const uint n = n0 + i % (FRAGS * 8u);
        if (addResidual != 0u) y += float(R[row * yStride + n]);
        Y[row * yStride + n] = half(y);
    }
}

#define DFLASH_SKINNY_VARIANT(name, ...)                                          \
    template [[host_name(name)]] [[kernel]]                                       \
    decltype(dflash_skinny_variant<__VA_ARGS__>) dflash_skinny_variant<__VA_ARGS__>;
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8", 4u, 8u, 0u, false, 0u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_nox", 4u, 8u, 1u, false, 0u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_nomma", 4u, 8u, 3u, false, 0u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_xa", 4u, 8u, 0u, false, 1u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_xp", 4u, 8u, 0u, false, 2u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_xpa", 4u, 8u, 0u, false, 3u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x8_xpa_packed", 4u, 8u, 0u, true, 3u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x4", 4u, 4u, 0u, false, 0u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x4_xa", 4u, 4u, 0u, false, 1u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x4_xpa", 4u, 4u, 0u, false, 3u)
DFLASH_SKINNY_VARIANT("dflash_skinny_4x2_xpa", 4u, 2u, 0u, false, 3u)
#undef DFLASH_SKINNY_VARIANT

// ----------------------------------------------------------------------------
// The skinny product with W in 4-bit affine form (`EMONE_DFLASH_WEIGHTS=q4`),
// made from the checkpoint's bf16 at load as the target's weights are made:
// eight values a word, low nibble first, and a bf16 scale and bias per 64
// values along K of each row, w = q * scale + bias. The layout is
// dflash_gemm_bf16_skinny's with 64-wide K steps, one quantization group
// each: a lane loads sixteen consecutive values of one W row (two words) and
// that group's scale and bias, and the fragments take K as
//
//   step s (0 ... 7), fragment column (A) or row (B) 2p + e  ->  k = k0 + 16p + 2s + e
//
// so of each X row a lane reads sixteen halves and keeps every other one.
// K must be a multiple of 64 and N of 32, each row stride of X a multiple of
// 8 and X 16-byte aligned; rows of X past M read as zero.
// ----------------------------------------------------------------------------
kernel void dflash_gemm_q4_skinny(
    device const uint*   W       [[buffer(0)]],   // [N, K / 8] packed
    device const half*   X       [[buffer(1)]],   // [M, xStride]
    device half*         Y       [[buffer(2)]],   // [M, yStride]
    device const half*   R       [[buffer(3)]],   // residual, [M, yStride]
    constant uint&       N       [[buffer(4)]],
    constant uint&       K       [[buffer(5)]],
    constant uint&       M       [[buffer(6)]],
    constant uint&       xStride [[buffer(7)]],
    constant uint&       yStride [[buffer(8)]],
    constant uint&       addResidual [[buffer(9)]],
    device const ushort* S       [[buffer(10)]],  // [N, K / 64] bf16 bits
    device const ushort* B       [[buffer(11)]],  // [N, K / 64] bf16 bits
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tiles[kSkinnySlices * kSkinnyRows * kSkinnyCols];
    const uint n0 = tg * kSkinnyCols;
    // This lane's (row, column) in an 8 x 8 fragment, as in the bf16 kernel.
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    const uint chunks = K / 64u;
    const uint per = (chunks + kSkinnySlices - 1u) / kSkinnySlices;
    const uint cBegin = min(chunks, sg * per);
    const uint cEnd = min(chunks, cBegin + per);

    // A: W row n0 + 8 f + fm, columns 2p + e with p = fn / 2 -> k0 + 8 fn + 2 s + e,
    // i.e. words (k0 + 8 fn) / 8 and the one after.
    const uint wordsPerRow = K / 8u;
    const uint groupsPerRow = K / 64u;
    device const uint* wRow = W + ulong(n0 + fm) * wordsPerRow + fn;
    device const ushort* sRow = S + ulong(n0 + fm) * groupsPerRow;
    device const ushort* bRow = B + ulong(n0 + fm) * groupsPerRow;
    // B: fragment row fm -> k0 + 8 (fm & ~1) + 2 s + (fm & 1), for X rows
    // fn + e (first eight rows) and 8 + fn + e (second eight).
    const uint xk = 8u * (fm & ~1u);
    const uint xe = fm & 1u;
    device const half* xRows[2][2];
    bool xLive[2][2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < 2u; ++e) {
            const uint m = 8u * h + fn + e;
            xLive[h][e] = m < M;
            xRows[h][e] = X + (xLive[h][e] ? m * xStride : 0u) + xk;
        }
    }

    simdgroup_float8x8 acc[kSkinnyFrags][2];
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < kSkinnyFrags; ++f) {
        acc[f][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[f][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint2 w[kSkinnyFrags];
    float scale[kSkinnyFrags];
    float bias[kSkinnyFrags];
    if (cBegin < cEnd) {
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) {
            const ulong row = ulong(8u * f);
            w[f] = *reinterpret_cast<device const uint2*>(
                wRow + row * wordsPerRow + cBegin * 8u);
            scale[f] = as_type<float>(uint(sRow[row * groupsPerRow + cBegin]) << 16);
            bias[f] = as_type<float>(uint(bRow[row * groupsPerRow + cBegin]) << 16);
        }
    }
    for (uint c = cBegin; c < cEnd; ++c) {
        const uint k0 = c * 64u;
        // The next step's weights are in flight while this one multiplies.
        uint2 wNext[kSkinnyFrags];
        float scaleNext[kSkinnyFrags];
        float biasNext[kSkinnyFrags];
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) {
            const ulong row = ulong(8u * f);
            const bool more = c + 1u < cEnd;
            wNext[f] = more
                ? *reinterpret_cast<device const uint2*>(
                      wRow + row * wordsPerRow + (c + 1u) * 8u)
                : uint2(0u);
            scaleNext[f] = more
                ? as_type<float>(uint(sRow[row * groupsPerRow + c + 1u]) << 16) : 0.0f;
            biasNext[f] = more
                ? as_type<float>(uint(bRow[row * groupsPerRow + c + 1u]) << 16) : 0.0f;
        }
        // Of each X row's sixteen values the lane keeps elements xe, 2 + xe,
        // ..., 14 + xe: element s for step s.
        float xv[2][2][8];
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2u; ++e) {
                _Pragma("clang loop unroll(full)")
                for (uint q = 0; q < 4u; ++q) {
                    float4 v = float4(0.0f);
                    if (xLive[h][e]) {
                        v = float4(*reinterpret_cast<device const half4*>(
                            xRows[h][e] + k0 + 4u * q));
                    }
                    xv[h][e][2u * q] = xe == 0u ? v.x : v.y;
                    xv[h][e][2u * q + 1u] = xe == 0u ? v.z : v.w;
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < 8u; ++s) {
            simdgroup_float8x8 b[2];
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h) {
                b[h].thread_elements()[0] = xv[h][0][s];
                b[h].thread_elements()[1] = xv[h][1][s];
            }
            _Pragma("clang loop unroll(full)")
            for (uint f = 0; f < kSkinnyFrags; ++f) {
                const uint u = s < 4u ? w[f].x : w[f].y;
                const uint shift = 8u * (s % 4u);
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float((u >> shift) & 0xFu) * scale[f] + bias[f];
                a.thread_elements()[1] = float((u >> (shift + 4u)) & 0xFu) * scale[f] + bias[f];
                simdgroup_multiply_accumulate(acc[f][0], a, b[0], acc[f][0]);
                simdgroup_multiply_accumulate(acc[f][1], a, b[1], acc[f][1]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint f = 0; f < kSkinnyFrags; ++f) {
            w[f] = wNext[f];
            scale[f] = scaleNext[f];
            bias[f] = biasNext[f];
        }
    }

    // acc[f][h] holds Y^T: (fm, fn + e) is column n0 + 8 f + fm of row
    // 8 h + fn + e. Each slice's tile as [row][column], then the sum.
    threadgroup float* mine = tiles + sg * (kSkinnyRows * kSkinnyCols);
    _Pragma("clang loop unroll(full)")
    for (uint f = 0; f < kSkinnyFrags; ++f) {
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            const uint col = 8u * f + fm;
            const uint row = 8u * h + fn;
            mine[row * kSkinnyCols + col] = acc[f][h].thread_elements()[0];
            mine[(row + 1u) * kSkinnyCols + col] = acc[f][h].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kSkinnyRows * kSkinnyCols; i += kSkinnySlices * 32u) {
        const uint row = i / kSkinnyCols;
        if (row >= M) continue;
        float y = 0.0f;
        for (uint t = 0; t < kSkinnySlices; ++t) y += tiles[t * (kSkinnyRows * kSkinnyCols) + i];
        const uint n = n0 + i % kSkinnyCols;
        if (addResidual != 0u) y += float(R[row * yStride + n]);
        Y[row * yStride + n] = half(y);
    }
}

// ----------------------------------------------------------------------------
// The drafter's head on several rows at once: Y[r, n] = X[r] . W[n] for the
// target's 4-bit affine head (eight values a word, low nibble first; a bf16
// scale and bias per `groupSize` values along K, per output row). Every weight
// word is read once for all `kHeadRows` rows (a function constant, 1 ... 8),
// unlike the decode GEMV (once per row) and with none of a 32-row QMM tile's
// padding. A draft need not be exact, so the sum is regrouped as
// scale * (q . x) + bias * sum(x) per group, in fp32.
//
// A simdgroup owns kHeadCols output columns; lane l takes K values
// 8 l ... 8 l + 7 of each 256-wide step, holding the rows' inputs there in
// registers for all its columns. K must be a multiple of 8 and of nothing
// else (lanes past K sit out), and groupSize a multiple of 8.
// ----------------------------------------------------------------------------
constant uint kHeadRows [[function_constant(0)]];
constant constexpr uint kHeadRowsMax = 8;
constant constexpr uint kHeadCols = 4;
constant constexpr uint kHeadSimdgroups = 2;

kernel void dflash_head_q4_rows(
    device const uint*   W         [[buffer(0)]],   // [N, K / 8] packed
    device const ushort* S         [[buffer(1)]],   // [N, K / groupSize] bf16
    device const ushort* B         [[buffer(2)]],
    device const half*   X         [[buffer(3)]],   // [kHeadRows, K]
    device half*         Y         [[buffer(4)]],   // [kHeadRows, N]
    constant uint&       N         [[buffer(5)]],
    constant uint&       K         [[buffer(6)]],
    constant uint&       groupSize [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = (tg * kHeadSimdgroups + sg) * kHeadCols;
    if (n0 >= N) return;
    const uint words = K / 8u;
    const uint groups = K / groupSize;
    float acc[kHeadCols][kHeadRowsMax];
    for (uint c = 0; c < kHeadCols; ++c) {
        for (uint r = 0; r < kHeadRowsMax; ++r) acc[c][r] = 0.0f;
    }
    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 xa[kHeadRowsMax];
        float4 xb[kHeadRowsMax];
        float xsum[kHeadRowsMax];
        for (uint r = 0; r < kHeadRowsMax; ++r) {
            if (r < kHeadRows) {
                device const half* xr = X + r * K + k;
                xa[r] = float4(*reinterpret_cast<device const half4*>(xr));
                xb[r] = float4(*reinterpret_cast<device const half4*>(xr + 4));
                xsum[r] = dot(xa[r] + xb[r], float4(1.0f));
            } else {
                xa[r] = float4(0.0f);
                xb[r] = float4(0.0f);
                xsum[r] = 0.0f;
            }
        }
        const uint g = k / groupSize;
        for (uint c = 0; c < kHeadCols; ++c) {
            const uint n = n0 + c;
            if (n >= N) break;
            const uint packed = W[n * words + k / 8u];
            const float s = as_type<float>(uint(S[n * groups + g]) << 16);
            const float b = as_type<float>(uint(B[n * groups + g]) << 16);
            const float4 qa = float4(
                float(packed & 0xFu), float((packed >> 4) & 0xFu),
                float((packed >> 8) & 0xFu), float((packed >> 12) & 0xFu));
            const float4 qb = float4(
                float((packed >> 16) & 0xFu), float((packed >> 20) & 0xFu),
                float((packed >> 24) & 0xFu), float(packed >> 28));
            for (uint r = 0; r < kHeadRowsMax; ++r) {
                if (r < kHeadRows) {
                    acc[c][r] += s * (dot(qa, xa[r]) + dot(qb, xb[r])) + b * xsum[r];
                }
            }
        }
    }
    for (uint c = 0; c < kHeadCols; ++c) {
        const uint n = n0 + c;
        if (n >= N) break;
        for (uint r = 0; r < kHeadRowsMax; ++r) {
            if (r < kHeadRows) {
                const float v = simd_sum(acc[c][r]);
                if (lane == 0u) Y[r * N + n] = half(v);
            }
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
// causal), as the reference's masks. Head width 128. A query's keys
// interleave across eight simdgroups by key mod 8, each with its own online
// softmax, merged at the end in simdgroup order. The three helpers below are
// that arithmetic; both layouts call them. Fast math may still contract the
// same sums differently in the two kernels, so a value can move by an fp16
// ulp (a draft need not be exact).
// ----------------------------------------------------------------------------
static inline bool draft_visible(int kp, int qp, uint causal, uint window) {
    bool visible = !(causal != 0u && kp > qp);
    if (window != 0u) {
        if (qp - kp >= int(window)) visible = false;
        if (causal == 0u && kp - qp >= int(window)) visible = false;
    }
    return visible;
}

// One key into one simdgroup's online softmax for one query (lane: 4 dims).
static inline void draft_attend(
    thread float& m, thread float& l, thread float4& o, float4 q, float4 k, float4 v
) {
    const float score = simd_sum(dot(q, k));
    const float mNew = max(m, score);
    const float alpha = exp(m - mNew);
    const float p = exp(score - mNew);
    l = l * alpha + p;
    o = o * alpha + p * v;
    m = mNew;
}

// The eight simdgroups' softmaxes for one query: maxima tm[0..7], sums
// tl[0..7], outputs to[s * 128 ...]; returns this lane's 4 dims.
static inline float4 draft_attend_merge(
    threadgroup const float* tm, threadgroup const float* tl, threadgroup const float* to,
    uint d0
) {
    float best = kDraftNegative;
    for (uint s = 0; s < 8u; ++s) best = max(best, tm[s]);
    float total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < 8u; ++s) {
        if (tl[s] == 0.0f) continue;
        const float f = exp(tm[s] - best);
        total += tl[s] * f;
        threadgroup const float* os = to + s * 128u + d0;
        acc += f * float4(os[0], os[1], os[2], os[3]);
    }
    return total > 0.0f ? acc / total : float4(0.0f);
}

// One threadgroup of eight simdgroups per (head, row): every query head reads
// its K/V head's keys on its own (`EMONE_DFLASH_ATTN=head`).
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
    threadgroup float to[8 * 128];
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
        if (!draft_visible(int(key), qp, causal, window)) continue;
        const float4 k = float4(
            *reinterpret_cast<device const half4*>(Kc + key * kvStride + kvHead * 128u + d0));
        const float4 v = float4(
            *reinterpret_cast<device const half4*>(Vc + key * kvStride + kvHead * 128u + d0));
        draft_attend(m, l, o, q, k, v);
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    to[sg * 128u + d0] = o.x;
    to[sg * 128u + d0 + 1] = o.y;
    to[sg * 128u + d0 + 2] = o.z;
    to[sg * 128u + d0 + 3] = o.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const float4 out = draft_attend_merge(tm, tl, to, d0);
    *reinterpret_cast<device half4*>(O + row * qStride + head * 128u + d0) = half4(out);
}

// ----------------------------------------------------------------------------
// The same attention with one threadgroup per (K/V head, kAttnRows block
// rows) serving all kAttnGroup query heads that share the K/V head (function
// constants): each key's K and V rows are read once for every query there,
// where the per-head layout reads them once per (head, row), which is what
// made a long context's drafting slow. Each query keeps its own softmax per
// simdgroup on the same keys (key mod 8) and is merged the same way. Keys no row of the threadgroup can see add
// nothing, so the walk starts at the first key its first row sees, rounded
// down to a multiple of 8 so that every key stays with its simdgroup, and
// (causal) stops after its last row's position.
// ----------------------------------------------------------------------------
constant uint kAttnGroup [[function_constant(1)]];
constant uint kAttnRows [[function_constant(2)]];
constant constexpr uint kAttnGroupMax = 4;
constant constexpr uint kAttnRowsMax = 2;

kernel void dflash_block_attention_group(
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
    uint2 tg   [[threadgroup_position_in_grid]],  // (K/V head, row block)
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tm[kAttnGroupMax * 8];
    threadgroup float tl[kAttnGroupMax * 8];
    threadgroup float to[kAttnGroupMax * 8 * 128];
    const uint kvHead = tg.x;
    const uint row0 = tg.y * kAttnRows;
    const uint d0 = lane * 4u;
    const uint qStride = heads * 128u;
    const uint kvStride = kvHeads * 128u;
    const uint keys = ctx + M;

    float4 q[kAttnRowsMax][kAttnGroupMax];
    float4 o[kAttnRowsMax][kAttnGroupMax];
    float m[kAttnRowsMax][kAttnGroupMax];
    float l[kAttnRowsMax][kAttnGroupMax];
    int qp[kAttnRowsMax];
    bool live[kAttnRowsMax];
    uint last = row0;
    for (uint r = 0; r < kAttnRowsMax; ++r) {
        live[r] = r < kAttnRows && row0 + r < M;
        qp[r] = int(ctx + row0 + r);
        if (live[r]) last = row0 + r;
        for (uint g = 0; g < kAttnGroupMax; ++g) {
            q[r][g] = float4(0.0f);
            if (live[r] && g < kAttnGroup) {
                const uint head = kvHead * kAttnGroup + g;
                q[r][g] = float4(*reinterpret_cast<device const half4*>(
                    Q + (row0 + r) * qStride + head * 128u + d0)) * scale;
            }
            o[r][g] = float4(0.0f);
            m[r][g] = kDraftNegative;
            l[r][g] = 0.0f;
        }
    }
    uint begin = 0u;
    if (window != 0u && qp[0] >= int(window)) begin = (uint(qp[0]) - window + 1u) & ~7u;
    const uint end = causal != 0u ? min(keys, ctx + last + 1u) : keys;

    for (uint key = begin + sg; key < end; key += 8u) {
        bool see[kAttnRowsMax];
        bool any = false;
        for (uint r = 0; r < kAttnRowsMax; ++r) {
            see[r] = live[r] && draft_visible(int(key), qp[r], causal, window);
            any = any || see[r];
        }
        if (!any) continue;
        const float4 k = float4(
            *reinterpret_cast<device const half4*>(Kc + key * kvStride + kvHead * 128u + d0));
        const float4 v = float4(
            *reinterpret_cast<device const half4*>(Vc + key * kvStride + kvHead * 128u + d0));
        for (uint r = 0; r < kAttnRowsMax; ++r) {
            if (!see[r]) continue;
            for (uint g = 0; g < kAttnGroupMax; ++g) {
                if (g < kAttnGroup) draft_attend(m[r][g], l[r][g], o[r][g], q[r][g], k, v);
            }
        }
    }

    // One row at a time through threadgroup memory: every simdgroup's softmax
    // for the row's heads, then simdgroup g merges head g.
    for (uint r = 0; r < kAttnRowsMax; ++r) {
        if (!live[r]) break;  // the same for the whole threadgroup
        for (uint g = 0; g < kAttnGroupMax; ++g) {
            if (g >= kAttnGroup) break;
            threadgroup float* os = to + (g * 8u + sg) * 128u + d0;
            os[0] = o[r][g].x;
            os[1] = o[r][g].y;
            os[2] = o[r][g].z;
            os[3] = o[r][g].w;
            if (lane == 0u) {
                tm[g * 8u + sg] = m[r][g];
                tl[g * 8u + sg] = l[r][g];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < kAttnGroup) {
            const float4 out =
                draft_attend_merge(tm + sg * 8u, tl + sg * 8u, to + sg * 8u * 128u, d0);
            const uint head = kvHead * kAttnGroup + sg;
            *reinterpret_cast<device half4*>(O + (row0 + r) * qStride + head * 128u + d0) =
                half4(out);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

// ----------------------------------------------------------------------------
// Greedy picks for a verify block's rows. The sampler's `sample` kernel at
// temperature 0 returns the lowest id among the maxima of a row's fp16
// probabilities, whatever order its one threadgroup reduces in; these kernels
// return the same id from many threadgroups. Stage 1: one threadgroup per
// (tile of kArgmaxTile ids) of one row's probabilities; stage 2: one simdgroup
// per row over its tiles. Probabilities are in [0, 1], so -1 is "none yet".
// ----------------------------------------------------------------------------
constant constexpr uint kArgmaxTile = 4096;
constant constexpr uint kArgmaxThreads = 256;

kernel void spec_argmax_tiles(
    device const half* probs   [[buffer(0)]],   // [V], one row's
    device float*      tileVal [[buffer(1)]],   // [rows, tiles]
    device uint*       tileIdx [[buffer(2)]],
    constant uint&     V       [[buffer(3)]],
    constant uint&     row     [[buffer(4)]],
    constant uint&     tiles   [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[kArgmaxThreads / 32];
    threadgroup uint si[kArgmaxThreads / 32];
    const uint begin = tile * kArgmaxTile;
    const uint end = min(V, begin + kArgmaxTile);
    float best = -1.0f;
    uint bestId = 0xFFFFFFFFu;
    // Ascending ids per thread with a strict compare: each thread keeps the
    // lowest id of its own maximum.
    for (uint i = begin + lid; i < end; i += kArgmaxThreads) {
        const float p = float(probs[i]);
        if (p > best) {
            best = p;
            bestId = i;
        }
    }
    const float m = simd_max(best);
    const uint id = simd_min(best == m ? bestId : 0xFFFFFFFFu);
    if (lane == 0u) {
        sv[sg] = m;
        si[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float v = sv[0];
        uint j = si[0];
        for (uint s = 1u; s < kArgmaxThreads / 32; ++s) {
            if (sv[s] > v || (sv[s] == v && si[s] < j)) {
                v = sv[s];
                j = si[s];
            }
        }
        tileVal[row * tiles + tile] = v;
        tileIdx[row * tiles + tile] = j;
    }
}

kernel void spec_argmax_rows(
    device const float* tileVal [[buffer(0)]],   // [rows, tiles]
    device const uint*  tileIdx [[buffer(1)]],
    device uint*        picks   [[buffer(2)]],   // [rows]
    constant uint&      tiles   [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best = -1.0f;
    uint bestId = 0xFFFFFFFFu;
    for (uint t = lane; t < tiles; t += 32u) {
        const float v = tileVal[row * tiles + t];
        const uint i = tileIdx[row * tiles + t];
        if (v > best || (v == best && i < bestId)) {
            best = v;
            bestId = i;
        }
    }
    const float m = simd_max(best);
    const uint id = simd_min(best == m ? bestId : 0xFFFFFFFFu);
    // No id at all (an empty row) falls back to 0, as `sample` does.
    if (lane == 0u) picks[row] = id == 0xFFFFFFFFu ? 0u : id;
}
