#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

constant constexpr uint kPrefillGroupSize = 64;
constant constexpr uint kPrefillRmsMaxSimdGroups = 8;
// 512, for Qwen3.8-Flash-Next. This sizes a threadgroup score array AND
// clamps the scored range (`NE = min(num_experts, ...)`), so a model with more
// experts than this does not fail -- it silently scores only the first N and
// routes as if the rest did not exist. 512 floats is 2 KiB of threadgroup
// memory, well inside the limit.
constant constexpr uint kPrefillRouterMaxExperts = 512;
constant constexpr uint kPrefillRouterMaxTopK = 64;
constant constexpr uint kPrefillAttentionMaxSimdGroups = 16;
constant constexpr uint kPrefillMaxTileExperts = 16;
constant constexpr float kPrefillGeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kPrefillGeluCubicCoeff = 0.044715f;
constant uint FC_PREFILL_KV_RING_CAP [[function_constant(76)]];
// Unset/false = gelu_pytorch_tanh, true = silu (Qwen 3.6 SwiGLU).
constant bool FC_PREFILL_ACT_SILU [[function_constant(77)]];
// Packed affine weight width for chunked embedding, projections, and routed
// experts. Leaving it unset preserves the original INT4 specialization.
constant uint FC_PREFILL_AFFINE_BITS [[function_constant(78)]];
constant uint FC_PREFILL_ROUTER_BITS [[function_constant(79)]];

static inline uint prefill_affine_bits() {
    return is_function_constant_defined(FC_PREFILL_AFFINE_BITS)
        ? FC_PREFILL_AFFINE_BITS : 4u;
}

static inline uint prefill_affine_value(
    device const uint8_t* packed,
    uint element,
    uint bits
) {
    const uint bit_offset = element * bits;
    const uint byte_offset = bit_offset >> 3;
    const uint shift = bit_offset & 7u;
    uint word = uint(packed[byte_offset]);
    if (shift + bits > 8u) {
        word |= uint(packed[byte_offset + 1u]) << 8u;
    }
    return (word >> shift) & ((1u << bits) - 1u);
}

static inline float prefill_gelu_pytorch_tanh(float x) {
    const float x3 = x * x * x;
    float inner = kPrefillGeluSqrt2OverPi * (x + kPrefillGeluCubicCoeff * x3);
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

static inline float prefill_hidden_activation(float x) {
    if (is_function_constant_defined(FC_PREFILL_ACT_SILU) &&
        FC_PREFILL_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return prefill_gelu_pytorch_tanh(x);
}
kernel void prefill_embed_lookup_affine_block(
    device const uint8_t* table     [[buffer(0)]],
    device const bfloat*  scales    [[buffer(1)]],
    device const bfloat*  biases    [[buffer(2)]],
    device const uint*    tokens    [[buffer(3)]],
    device half*          out       [[buffer(4)]],
    constant uint&        T         [[buffer(5)]],
    constant uint&        D         [[buffer(6)]],
    constant float&       out_scale [[buffer(7)]],
    constant uint&        vocab     [[buffer(8)]],
    uint2                 gid       [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    const uint token = tokens[t];
    // OOB token guard: the CPU clamps routed token ids, but a clamped id can
    // still land at the table edge; never index past the vocab rows. Zero
    // embeddings keep the prefill pipeline well-defined for OOB tokens.
    if (token >= vocab) {
        out[t * D + d] = half(0.0f);
        return;
    }
    const uint groups_per_row = D / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = D * bits / 8u;
    device const uint8_t* row_q = table + token * row_bytes;
    device const bfloat*  row_s = scales + token * groups_per_row;
    device const bfloat*  row_b = biases + token * groups_per_row;

    const uint q = prefill_affine_value(row_q, d, bits);
    const float s = float(row_s[d / kPrefillGroupSize]);
    const float b = float(row_b[d / kPrefillGroupSize]);
    out[t * D + d] = half((float(q) * s + b) * out_scale);
}

static inline float prefill_rms_block_inv(
    device const half* x,
    uint D,
    float eps,
    uint lid,
    uint lsize,
    uint simd_lane_id,
    uint simd_group_id,
    uint simdgroups,
    threadgroup float* partial
) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        float v = float(x[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            partial[0] = rsqrt(v / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_block(
    device const half*   x       [[buffer(0)]],
    device const bfloat* weight  [[buffer(1)]],
    device half*         out     [[buffer(2)]],
    constant uint&       T       [[buffer(3)]],
    constant uint&       D       [[buffer(4)]],
    constant float&      eps     [[buffer(5)]],
    uint                 row     [[threadgroup_position_in_grid]],
    uint                 lid     [[thread_position_in_threadgroup]],
    uint                 lsize   [[threads_per_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]],
    uint                 sg      [[simdgroup_index_in_threadgroup]],
    uint                 sgs     [[simdgroups_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xr = x + row * D;
    device half* yr = out + row * D;
    const float inv = prefill_rms_block_inv(xr, D, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < D; i += lsize) {
        yr[i] = half(float(xr[i]) * inv * float(weight[i]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_bf16w_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device const bfloat* weight              [[buffer(1)]],
    device half*         out                 [[buffer(2)]],
    constant uint&       T                   [[buffer(3)]],
    constant uint&       head_dim            [[buffer(4)]],
    constant uint&       num_heads           [[buffer(5)]],
    constant uint&       token_stride_elems  [[buffer(6)]],
    constant float&      eps                 [[buffer(7)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv * float(weight[i]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void prefill_rmsnorm_no_scale_perhead_block(
    device const half*   x                   [[buffer(0)]],
    device half*         out                 [[buffer(1)]],
    constant uint&       T                   [[buffer(2)]],
    constant uint&       head_dim            [[buffer(3)]],
    constant uint&       num_heads           [[buffer(4)]],
    constant uint&       token_stride_elems  [[buffer(5)]],
    constant float&      eps                 [[buffer(6)]],
    uint3                tg                  [[threadgroup_position_in_grid]],
    uint3                lid3                [[thread_position_in_threadgroup]],
    uint3                lsize3              [[threads_per_threadgroup]],
    uint                 lane                [[thread_index_in_simdgroup]],
    uint                 sg                  [[simdgroup_index_in_threadgroup]],
    uint                 sgs                 [[simdgroups_per_threadgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint lid = lid3.x;
    const uint lsize = lsize3.x;
    if (t >= T || h >= num_heads) return;

    threadgroup float partial[kPrefillRmsMaxSimdGroups];
    device const half* xh = x + t * token_stride_elems + h * head_dim;
    device half* yh = out + t * token_stride_elems + h * head_dim;
    const float inv = prefill_rms_block_inv(xh, head_dim, eps, lid, lsize, lane, sg, sgs, partial);

    for (uint i = lid; i < head_dim; i += lsize) {
        yh[i] = half(float(xh[i]) * inv);
    }
}

struct PrefillTokenExpertPairMSL {
    uint token;
    uint expert;
    uint rank;
    uint weight_bits_and_reserved;
};

struct PrefillStreamedRoutedBlobsMSL {
    device const uint8_t* blob[kPrefillMaxTileExperts];
};

struct PrefillGroupedRoutedMoEStreamedParamsMSL {
    uint pair_start;
    uint pair_count;
    uint D;
    uint F;
    uint top_k;
    uint hidden_stride_elements;
    uint live_expert_count;
    uint local_expert_0;
    uint local_expert_1;
    uint local_expert_2;
    uint local_expert_3;
    uint local_expert_4;
    uint local_expert_5;
    uint local_expert_6;
    uint local_expert_7;
    uint local_expert_8;
    uint local_expert_9;
    uint local_expert_10;
    uint local_expert_11;
    uint local_expert_12;
    uint local_expert_13;
    uint local_expert_14;
    uint local_expert_15;
    uint gate_W_off;
    uint gate_s_off;
    uint gate_b_off;
    uint up_W_off;
    uint up_s_off;
    uint up_b_off;
    uint down_W_off;
    uint down_s_off;
    uint down_b_off;
};

static inline uint prefill_streamed_local_expert_id(
    constant PrefillGroupedRoutedMoEStreamedParamsMSL& p,
    uint slot
) {
    switch (slot) {
        case 0: return p.local_expert_0;
        case 1: return p.local_expert_1;
        case 2: return p.local_expert_2;
        case 3: return p.local_expert_3;
        case 4: return p.local_expert_4;
        case 5: return p.local_expert_5;
        case 6: return p.local_expert_6;
        case 7: return p.local_expert_7;
        case 8: return p.local_expert_8;
        case 9: return p.local_expert_9;
        case 10: return p.local_expert_10;
        case 11: return p.local_expert_11;
        case 12: return p.local_expert_12;
        case 13: return p.local_expert_13;
        case 14: return p.local_expert_14;
        default: return p.local_expert_15;
    }
}

static inline float prefill_moe_affine_gemv_row_dev(
    device const uint8_t* W,
    device const bfloat* S,
    device const bfloat* B,
    device const half* x,
    uint row,
    uint N
) {
    const uint groups = N / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = N * bits / 8u;
    device const uint8_t* W_row = W + row * row_bytes;
    device const bfloat* s_row = S + row * groups;
    device const bfloat* b_row = B + row * groups;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        device const half* xg = x + g * kPrefillGroupSize;
        float dot_qx = 0.0f;
        float sum_x = 0.0f;
        if (bits == 4u) {
            device const uint8_t* Wg = W_row + g * (kPrefillGroupSize / 2u);
            for (uint k = 0; k < kPrefillGroupSize / 2u; ++k) {
                const uint8_t packed = Wg[k];
                const float x0 = float(xg[2u * k]);
                const float x1 = float(xg[2u * k + 1u]);
                dot_qx = fma(float(uint(packed & 0x0Fu)), x0, dot_qx);
                dot_qx = fma(float(uint(packed >> 4)), x1, dot_qx);
                sum_x += x0 + x1;
            }
        } else {
            const uint group_base = g * kPrefillGroupSize;
            for (uint k = 0; k < kPrefillGroupSize; ++k) {
                const float xv = float(xg[k]);
                const uint q = prefill_affine_value(W_row, group_base + k, bits);
                dot_qx = fma(float(q), xv, dot_qx);
                sum_x += xv;
            }
        }
        acc = fma(scale, dot_qx, acc);
        acc = fma(bias, sum_x, acc);
    }
    return acc;
}

kernel void prefill_router_block(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device const bfloat*  per_expert_scale [[buffer(5)]],
    device uint*          out_indices      [[buffer(6)]],
    device half*          out_weights      [[buffer(7)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        top_k            [[buffer(11)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    uint                  row              [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_position_in_threadgroup]],
    uint                  tg_size          [[threads_per_threadgroup]]
) {
    if (row >= T) return;
    threadgroup float scores[kPrefillRouterMaxExperts];
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const half* row_hidden = hidden + row * hidden_stride;

    for (uint e = tid; e < NE; e += tg_size) {
        const uint n_groups = D / kPrefillGroupSize;
        const uint bits = is_function_constant_defined(FC_PREFILL_ROUTER_BITS)
            ? FC_PREFILL_ROUTER_BITS : 8u;
        const uint row_bytes = D * bits / 8u;
        device const uint8_t* W_row = W + e * row_bytes;
        device const bfloat* s_row = scales + e * n_groups;
        device const bfloat* b_row = biases + e * n_groups;

        float acc = 0.0f;
        // bits == 16: the router was promoted to the checkpoint's own bf16.
        // `row_bytes` above is already D * 16 / 8, the byte length of a bf16
        // row, so only the read changes. Kept in step with the decode path in
        // moe.metal -- prefill and decode must agree on routing or a prompt
        // and its continuation would select different experts.
        if (bits == 16u) {
            device const bfloat* W_bf = (device const bfloat*)W_row;
            for (uint g = 0; g < n_groups; ++g) {
                device const half* xg = row_hidden + g * kPrefillGroupSize;
                device const bfloat* eg = effective_scale + g * kPrefillGroupSize;
                for (uint k = 0; k < kPrefillGroupSize; ++k) {
                    const uint idx = g * kPrefillGroupSize + k;
                    acc = fma(float(W_bf[idx]),
                              float(xg[k]) * float(eg[k]), acc);
                }
            }
        } else {
        for (uint g = 0; g < n_groups; ++g) {
            float s = float(s_row[g]);
            float b = float(b_row[g]);
            device const half* xg = row_hidden + g * kPrefillGroupSize;
            device const bfloat* eg = effective_scale + g * kPrefillGroupSize;
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            for (uint k = 0; k < kPrefillGroupSize; ++k) {
                float q = float(prefill_affine_value(
                    W_row, g * kPrefillGroupSize + k, bits));
                float xv = float(xg[k]) * float(eg[k]);
                dot_qx = fma(q, xv, dot_qx);
                sum_x += xv;
            }
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x, acc);
        }
        }
        scores[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint top_idx[kPrefillRouterMaxTopK];
        float top_score[kPrefillRouterMaxTopK];
        for (uint i = 0; i < kPrefillRouterMaxTopK; ++i) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        }

        for (uint e = 0; e < NE; ++e) {
            float s = scores[e];
            // Strictly less than, mirroring the decode router. `<=` skipped an
            // expert on an exact tie with the k-th score, while decode admitted
            // it and let the lower-index tie-break decide -- so a prompt and its
            // continuation could select different experts for identical logits,
            // which this kernel's own nearby comment forbids.
            if (KK > 0 && s < top_score[KK - 1]) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_score[i] = top_score[i - 1];
            }
            top_idx[pos] = e;
            top_score[pos] = s;
        }

        float max_s = top_score[0];
        float sum_exp = 0.0f;
        float exps[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            float e = fast::exp(top_score[i] - max_s);
            exps[i] = e;
            sum_exp += e;
        }
        for (uint i = 0; i < KK; ++i) {
            const uint expert_idx = top_idx[i];
            const float w = exps[i] / sum_exp;
            const float gain = float(per_expert_scale[expert_idx]);
            out_indices[row * top_k + i] = expert_idx;
            out_weights[row * top_k + i] = half(w * gain);
        }
    }
}

// `prefill_router_block` for 8 tokens per threadgroup. That kernel gave
// every expert a thread that streamed the token's whole hidden row and its own
// weight row, ~6 MB of cache traffic per token, and ran the top-k on one
// thread; ~0.32 s per Qwen3.8 layer at 16.9K tokens. Here 256 threads stage
// the 8 rows' scaled inputs in threadgroup memory 256 columns at a time, each
// weight is decoded once for all 8 rows, and 8 threads run the top-k, one per
// row. Every (row, expert) score is the same sequence of fused multiply-adds
// in the same order as `prefill_router_block`, so the routing is identical.
constant constexpr uint kPrefillRouterRows = 8u;
constant constexpr uint kPrefillRouterCols = 256u;
constant constexpr uint kPrefillRouterThreads = 256u;
constant constexpr uint kPrefillRouterExpertsPerThread =
    kPrefillRouterMaxExperts / kPrefillRouterThreads;

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void prefill_router_rows(
    device const uint8_t* W                [[buffer(0)]],
    device const bfloat*  scales           [[buffer(1)]],
    device const bfloat*  biases           [[buffer(2)]],
    device const half*    hidden           [[buffer(3)]],
    device const bfloat*  effective_scale  [[buffer(4)]],
    device const bfloat*  per_expert_scale [[buffer(5)]],
    device uint*          out_indices      [[buffer(6)]],
    device half*          out_weights      [[buffer(7)]],
    constant uint&        T                [[buffer(8)]],
    constant uint&        num_experts      [[buffer(9)]],
    constant uint&        D                [[buffer(10)]],
    constant uint&        top_k            [[buffer(11)]],
    constant uint&        hidden_stride    [[buffer(12)]],
    uint                  tile             [[threadgroup_position_in_grid]],
    uint                  tid              [[thread_position_in_threadgroup]]
) {
    threadgroup float xv[kPrefillRouterRows * kPrefillRouterCols];
    threadgroup float scores[kPrefillRouterRows * kPrefillRouterMaxExperts];
    const uint row0 = tile * kPrefillRouterRows;
    if (row0 >= T) return;
    const uint rows = min(kPrefillRouterRows, T - row0);
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    const uint n_groups = D / kPrefillGroupSize;
    const uint bits = is_function_constant_defined(FC_PREFILL_ROUTER_BITS)
        ? FC_PREFILL_ROUTER_BITS : 8u;
    const uint row_bytes = D * bits / 8u;

    float acc[kPrefillRouterExpertsPerThread][kPrefillRouterRows];
    for (uint j = 0; j < kPrefillRouterExpertsPerThread; ++j) {
        for (uint r = 0; r < kPrefillRouterRows; ++r) acc[j][r] = 0.0f;
    }

    for (uint c0 = 0; c0 < D; c0 += kPrefillRouterCols) {
        const uint cols = min(kPrefillRouterCols, D - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < kPrefillRouterRows * kPrefillRouterCols; i += kPrefillRouterThreads) {
            const uint r = i / kPrefillRouterCols;
            const uint c = i % kPrefillRouterCols;
            xv[i] = (r < rows && c < cols)
                ? float(hidden[(row0 + r) * hidden_stride + c0 + c]) * float(effective_scale[c0 + c])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < kPrefillRouterExpertsPerThread; ++j) {
            const uint e = tid + j * kPrefillRouterThreads;
            if (e >= NE) continue;
            device const uint8_t* W_row = W + e * row_bytes;
            for (uint g = c0 / kPrefillGroupSize; g < (c0 + cols) / kPrefillGroupSize; ++g) {
                const uint gc = g * kPrefillGroupSize - c0;  // group's first staged column
                if (bits == 16u) {
                    device const bfloat* W_bf = (device const bfloat*)W_row;
                    for (uint k = 0; k < kPrefillGroupSize; ++k) {
                        const float w = float(W_bf[g * kPrefillGroupSize + k]);
                        for (uint r = 0; r < kPrefillRouterRows; ++r) {
                            acc[j][r] = fma(w, xv[r * kPrefillRouterCols + gc + k], acc[j][r]);
                        }
                    }
                } else {
                    const float s = float(scales[e * n_groups + g]);
                    const float b = float(biases[e * n_groups + g]);
                    float dot_qx[kPrefillRouterRows];
                    float sum_x[kPrefillRouterRows];
                    for (uint r = 0; r < kPrefillRouterRows; ++r) { dot_qx[r] = 0.0f; sum_x[r] = 0.0f; }
                    for (uint k = 0; k < kPrefillGroupSize; ++k) {
                        const float q = float(prefill_affine_value(
                            W_row, g * kPrefillGroupSize + k, bits));
                        for (uint r = 0; r < kPrefillRouterRows; ++r) {
                            const float x = xv[r * kPrefillRouterCols + gc + k];
                            dot_qx[r] = fma(q, x, dot_qx[r]);
                            sum_x[r] += x;
                        }
                    }
                    for (uint r = 0; r < kPrefillRouterRows; ++r) {
                        acc[j][r] = fma(s, dot_qx[r], acc[j][r]);
                        acc[j][r] = fma(b, sum_x[r], acc[j][r]);
                    }
                }
            }
        }
    }
    for (uint j = 0; j < kPrefillRouterExpertsPerThread; ++j) {
        const uint e = tid + j * kPrefillRouterThreads;
        if (e >= NE) continue;
        for (uint r = 0; r < kPrefillRouterRows; ++r) {
            scores[r * kPrefillRouterMaxExperts + e] = acc[j][r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < rows) {
        const uint row = row0 + tid;
        threadgroup const float* row_scores = scores + tid * kPrefillRouterMaxExperts;
        uint top_idx[kPrefillRouterMaxTopK];
        float top_score[kPrefillRouterMaxTopK];
        for (uint i = 0; i < kPrefillRouterMaxTopK; ++i) {
            top_idx[i] = 0u;
            top_score[i] = -INFINITY;
        }
        for (uint e = 0; e < NE; ++e) {
            float s = row_scores[e];
            // Strictly less than, as `prefill_router_block` and decode.
            if (KK > 0 && s < top_score[KK - 1]) continue;
            uint pos = KK;
            for (uint i = 0; i < KK; ++i) {
                if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                    pos = i;
                    break;
                }
            }
            if (pos >= KK) continue;
            for (uint i = KK - 1; i > pos; --i) {
                top_idx[i] = top_idx[i - 1];
                top_score[i] = top_score[i - 1];
            }
            top_idx[pos] = e;
            top_score[pos] = s;
        }
        float max_s = top_score[0];
        float sum_exp = 0.0f;
        float exps[kPrefillRouterMaxTopK];
        for (uint i = 0; i < KK; ++i) {
            float e = fast::exp(top_score[i] - max_s);
            exps[i] = e;
            sum_exp += e;
        }
        for (uint i = 0; i < KK; ++i) {
            const uint expert_idx = top_idx[i];
            const float w = exps[i] / sum_exp;
            const float gain = float(per_expert_scale[expert_idx]);
            out_indices[row * top_k + i] = expert_idx;
            out_weights[row * top_k + i] = half(w * gain);
        }
    }
}

// Top-k + softmax over router logits a GEMM already wrote: one thread per
// token. `prefill_router_rows` computes the logits itself with one scalar FMA
// chain per expert, each lane reading its own expert's row a byte at a time
// -- ~82 ms per layer for a 16.9K-token chunk on an M1 Max, ~0.5 TFLOPS. With
// the logits from the tiled simdgroup QMM instead, only this selection is
// left. The rules are the rows kernel's: strictly-greater insertion, lower
// expert id first on a tie, softmax over the kept scores, then the
// per-expert gain. The logits are float, but their sums run in a different
// order over half-dequantized weights, so a near-tie at the k-th place can
// resolve differently than in the rows kernel.
kernel void prefill_router_topk_logits(
    device const float*   logits           [[buffer(0)]],
    device const bfloat*  per_expert_scale [[buffer(1)]],
    device uint*          out_indices      [[buffer(2)]],
    device half*          out_weights      [[buffer(3)]],
    constant uint&        T                [[buffer(4)]],
    constant uint&        num_experts      [[buffer(5)]],
    constant uint&        top_k            [[buffer(6)]],
    uint                  row              [[thread_position_in_grid]]
) {
    if (row >= T) return;
    const uint NE = min(num_experts, kPrefillRouterMaxExperts);
    const uint KK = min(top_k, kPrefillRouterMaxTopK);
    device const float* row_scores = logits + row * num_experts;
    uint top_idx[kPrefillRouterMaxTopK];
    float top_score[kPrefillRouterMaxTopK];
    for (uint i = 0; i < KK; ++i) {
        top_idx[i] = 0u;
        top_score[i] = -INFINITY;
    }
    for (uint e = 0; e < NE; ++e) {
        float s = row_scores[e];
        if (s < top_score[KK - 1]) continue;
        uint pos = KK;
        for (uint i = 0; i < KK; ++i) {
            if (s > top_score[i] || (s == top_score[i] && e < top_idx[i])) {
                pos = i;
                break;
            }
        }
        if (pos >= KK) continue;
        for (uint i = KK - 1; i > pos; --i) {
            top_idx[i] = top_idx[i - 1];
            top_score[i] = top_score[i - 1];
        }
        top_idx[pos] = e;
        top_score[pos] = s;
    }
    float max_s = top_score[0];
    float sum_exp = 0.0f;
    float exps[kPrefillRouterMaxTopK];
    for (uint i = 0; i < KK; ++i) {
        float e = fast::exp(top_score[i] - max_s);
        exps[i] = e;
        sum_exp += e;
    }
    for (uint i = 0; i < KK; ++i) {
        const uint expert_idx = top_idx[i];
        const float w = exps[i] / sum_exp;
        const float gain = float(per_expert_scale[expert_idx]);
        out_indices[row * top_k + i] = expert_idx;
        out_weights[row * top_k + i] = half(w * gain);
    }
}

kernel void prefill_moe_reduce_token_major(
    device const half* route_partials [[buffer(0)]],
    device const half* route_weights  [[buffer(1)]],
    device half*       h2             [[buffer(2)]],
    constant uint&     T              [[buffer(3)]],
    constant uint&     top_k          [[buffer(4)]],
    constant uint&     D              [[buffer(5)]],
    uint2              gid            [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (t >= T || d >= D) return;

    float acc = 0.0f;
    for (uint r = 0; r < top_k; ++r) {
        const uint partial_index = (t * top_k + r) * D + d;
        acc = fma(float(route_weights[t * top_k + r]),
                  float(route_partials[partial_index]),
                  acc);
    }
    h2[t * D + d] = half(acc);
}

kernel void prefill_grouped_routed_moe_batched_phase1(
    device const half*                                   hidden               [[buffer(0)]],
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         gate_up_act_scratch  [[buffer(7)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint f = gid.x;
    const uint pair_local = gid.y;
    if (f >= p.F || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const half* x = hidden + pair.token * p.hidden_stride_elements;
    device const uint8_t* gate_W = expert + p.gate_W_off;
    device const bfloat* gate_s = reinterpret_cast<device const bfloat*>(expert + p.gate_s_off);
    device const bfloat* gate_b = reinterpret_cast<device const bfloat*>(expert + p.gate_b_off);
    device const uint8_t* up_W = expert + p.up_W_off;
    device const bfloat* up_s = reinterpret_cast<device const bfloat*>(expert + p.up_s_off);
    device const bfloat* up_b = reinterpret_cast<device const bfloat*>(expert + p.up_b_off);

    const float gate = prefill_moe_affine_gemv_row_dev(gate_W, gate_s, gate_b, x, f, p.D);
    const float up = prefill_moe_affine_gemv_row_dev(up_W, up_s, up_b, x, f, p.D);
    const uint row_elements = p.pair_count * p.F;
    const uint index = pair_local * p.F + f;
    // Only the activated third region is ever read: batched_down consumes
    // `gate_up_act_scratch + 2 * pair_count * F`. The raw gate/up halves were
    // dead traffic — skip those stores (the layout offset stays so the
    // reader's math is unchanged).
    gate_up_act_scratch[2u * row_elements + index] =
        half(prefill_hidden_activation(gate) * up);
}

kernel void prefill_grouped_routed_moe_batched_down(
    device const PrefillTokenExpertPairMSL*              sorted_pairs         [[buffer(1)]],
    device half*                                         route_partials       [[buffer(5)]],
    device const half*                                   gate_up_act_scratch  [[buffer(7)]],
    device half*                                         down_scratch         [[buffer(8)]],
    device const PrefillStreamedRoutedBlobsMSL&          routed               [[buffer(9)]],
    constant PrefillGroupedRoutedMoEStreamedParamsMSL&   p                    [[buffer(10)]],
    uint2                                                gid                  [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint pair_local = gid.y;
    if (d >= p.D || pair_local >= p.pair_count) return;

    const PrefillTokenExpertPairMSL pair = sorted_pairs[p.pair_start + pair_local];
    uint local_slot = kPrefillMaxTileExperts;
    for (uint slot = 0; slot < p.live_expert_count; ++slot) {
        if (prefill_streamed_local_expert_id(p, slot) == pair.expert) {
            local_slot = slot;
            break;
        }
    }
    if (local_slot >= p.live_expert_count) return;

    device const uint8_t* expert = routed.blob[local_slot];
    device const uint8_t* down_W = expert + p.down_W_off;
    device const bfloat* down_s = reinterpret_cast<device const bfloat*>(expert + p.down_s_off);
    device const bfloat* down_b = reinterpret_cast<device const bfloat*>(expert + p.down_b_off);
    device const half* act = gate_up_act_scratch + 2u * p.pair_count * p.F + pair_local * p.F;
    const half value = half(prefill_moe_affine_gemv_row_dev(down_W, down_s, down_b, act, d, p.F));
    down_scratch[pair_local * p.D + d] = value;
    route_partials[(pair.token * p.top_k + pair.rank) * p.D + d] = value;
}

// ---- Routed experts as grouped GEMMs (EMONE_PREFILL_ROUTED_MPP) --------
//
// A tile's pairs are sorted by expert, so gathering their token rows gives each
// expert one contiguous block of rows for an MPP GEMM; the down GEMM's rows are
// then scattered back to the (token, rank) slots the reduce reads, unweighted,
// exactly where `prefill_grouped_routed_moe_batched_down` writes them.
// ---- Routed experts as one tiled QMM per projection -------------------------
//
// A streamed tile's (token, expert) pairs arrive gathered and sorted by expert,
// so each expert owns a contiguous run of rows. Here one launch covers every
// expert of the tile: each threadgroup takes up to 32 rows of one expert (a
// work item the host lays out) and 32 output columns, walks K in steps of 32,
// dequantizes that step of the expert's weights into threadgroup memory and
// multiplies on the simdgroup matrix units, four simdgroups of 16 x 16 each.
// The gate and up projections share the activation tile and run together,
// and the activation is applied before the store, so phase 1 is one launch
// and writes only the activated rows. Same tiling as MLX's steel QMM
// (affine_qmm_t / gather_qmm_rhs); the weights stay in Emone's layout
// (low nibble first, group-64 bf16 scales and biases per output row).
constant constexpr short kRoutedQMMBM = 32;
constant constexpr short kRoutedQMMBN = 32;
constant constexpr short kRoutedQMMBK = 32;
constant constexpr short kRoutedQMMLd = kRoutedQMMBK + 8;  // padded, half elements

struct PrefillRoutedQMMParams {
    uint N;
    uint K;
    uint w_off;     // first (gate, or down) projection
    uint s_off;
    uint b_off;
    uint w2_off;    // up, when fused
    uint s2_off;
    uint b2_off;
    uint group_size;
};

/// One work item: `rows` (<= 32) consecutive rows from `row`, all of the
/// expert in argument slot `slot`.
struct PrefillRoutedQMMWork {
    uint slot;
    uint row;
    uint rows;
    uint pad;
};

/// Dequantizes this thread's 8 weights of one 32 x 32 tile step into `dst`
/// ([n][k], padded rows): row `n`, columns `k8 .. k8 + 7` of the step at `k0`.
static inline void prefill_routed_qmm_load_w(
    device const uint8_t* wq, device const bfloat* sc, device const bfloat* bi,
    uint K, uint group_size, uint bits, uint n, uint k0, uint k8,
    threadgroup half* dst
) {
    const uint rowBytes = K * bits / 8u;
    device const uint8_t* w = wq + n * rowBytes + (k0 + k8) * bits / 8u;
    const uint groups = K / group_size;
    const uint g = (k0 + k8) / group_size;
    const float scale = float(sc[n * groups + g]);
    const float bias = float(bi[n * groups + g]);
    if (bits == 4u) {
        const uint packed = *reinterpret_cast<device const uint*>(w);
        for (uint e = 0u; e < 8u; ++e) {
            dst[e] = half(float((packed >> (4u * e)) & 0xFu) * scale + bias);
        }
    } else {
        const uint2 packed = *reinterpret_cast<device const uint2*>(w);
        for (uint e = 0u; e < 4u; ++e) {
            dst[e] = half(float((packed.x >> (8u * e)) & 0xFFu) * scale + bias);
            dst[4u + e] = half(float((packed.y >> (8u * e)) & 0xFFu) * scale + bias);
        }
    }
}

/// One projection's weights: packed rows, then its group scales and biases.
struct PrefillQMMWeights {
    device const uint8_t* w;
    device const bfloat* s;
    device const bfloat* b;
};

static inline PrefillQMMWeights prefill_qmm_weights(
    device const uint8_t* base, uint w_off, uint s_off, uint b_off
) {
    return {
        base + w_off,
        reinterpret_cast<device const bfloat*>(base + s_off),
        reinterpret_cast<device const bfloat*>(base + b_off)};
}

/// One BM x BN output tile: rows `item.row ..` (`item.rows` <= BM of them) of
/// x against `w1` (and `w2` when fused), columns from tg.x * BN. Four
/// simdgroups in a 2 x 2 grid, each (BM / 2) x (BN / 2) as 8 x 8 fragments.
template <bool kFused, short BM, short BN, typename OutT = half>
static inline void prefill_routed_qmm_body(
    device const half* x,
    device OutT* y,
    const PrefillQMMWeights w1,
    const PrefillQMMWeights w2,
    const PrefillRoutedQMMWork item,
    constant PrefillRoutedQMMParams& p,
    uint2 tg, ushort lid, ushort sg, ushort lane,
    threadgroup half* xs, threadgroup half* ws, threadgroup half* ws2
) {
    constexpr short TM = BM / 16;   // 8-row fragments per simdgroup
    constexpr short TN = BN / 16;   // 8-column fragments per simdgroup
    const uint n0 = tg.x * BN;
    if (n0 >= p.N) return;
    const uint bits = prefill_affine_bits();

    const ushort wm = sg / 2;
    const ushort wn = sg % 2;
    simdgroup_float8x8 acc[TM][TN];
    simdgroup_float8x8 acc2[kFused ? TM : 1][kFused ? TN : 1];
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < TM; ++i) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (kFused) acc2[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += kRoutedQMMBK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each task: 8 halves of one row of the step (4 tasks per row).
        _Pragma("clang loop unroll(full)")
        // BM >= 32: BM / 32 passes of all 128 threads (unchanged). BM = 16
        // (the short branch's small tiles): one pass of the first 64.
        for (short t = 0; t < (BM >= 32 ? BM / 32 : 1); ++t) {
            const uint task = lid + t * 128u;
            if (BM < 32 && task >= uint(BM) * 4u) break;
            const uint lr = task / 4u;
            const uint lk = (task % 4u) * 8u;
            threadgroup half* dx = xs + lr * kRoutedQMMLd + lk;
            if (lr < item.rows) {
                device const half* src = x + ulong(item.row + lr) * p.K + k0 + lk;
                *reinterpret_cast<threadgroup half4*>(dx) = *reinterpret_cast<device const half4*>(src);
                *reinterpret_cast<threadgroup half4*>(dx + 4) = *reinterpret_cast<device const half4*>(src + 4);
            } else {
                *reinterpret_cast<threadgroup half4*>(dx) = half4(0);
                *reinterpret_cast<threadgroup half4*>(dx + 4) = half4(0);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (short t = 0; t < BN / 32; ++t) {
            const uint task = lid + t * 128u;
            const uint lr = task / 4u;
            const uint lk = (task % 4u) * 8u;
            prefill_routed_qmm_load_w(
                w1.w, w1.s, w1.b, p.K, p.group_size, bits,
                n0 + lr, k0, lk, ws + lr * kRoutedQMMLd + lk);
            if (kFused) {
                prefill_routed_qmm_load_w(
                    w2.w, w2.s, w2.b, p.K, p.group_size, bits,
                    n0 + lr, k0, lk, ws2 + lr * kRoutedQMMLd + lk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (short kk = 0; kk < kRoutedQMMBK; kk += 8) {
            simdgroup_half8x8 a[TM];
            simdgroup_half8x8 b[TN];
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < TM; ++i) {
                simdgroup_load(a[i], xs + (wm * (BM / 2) + i * 8) * kRoutedQMMLd + kk, kRoutedQMMLd);
            }
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < TN; ++j) {
                // ws is [n][k]: the k x n operand, loaded transposed.
                simdgroup_load(b[j], ws + (wn * (BN / 2) + j * 8) * kRoutedQMMLd + kk, kRoutedQMMLd,
                               ulong2(0, 0), true);
            }
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < TM; ++i) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
            if (kFused) {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < TN; ++j) {
                    simdgroup_load(b[j], ws2 + (wn * (BN / 2) + j * 8) * kRoutedQMMLd + kk,
                                   kRoutedQMMLd, ulong2(0, 0), true);
                }
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < TM; ++i) {
                    _Pragma("clang loop unroll(full)")
                    for (short j = 0; j < TN; ++j) {
                        simdgroup_multiply_accumulate(acc2[i][j], a[i], b[j], acc2[i][j]);
                    }
                }
            }
        }
    }

    // This lane's (row, column) in an 8 x 8 matrix: elements 0 and 1 are
    // (fm, fn) and (fm, fn + 1).
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < TM; ++i) {
        const uint r = wm * (BM / 2) + i * 8 + fm;
        if (r >= item.rows) continue;
        device OutT* out = y + ulong(item.row + r) * p.N + n0 + wn * (BN / 2) + fn;
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < TN; ++j) {
            float v0 = acc[i][j].thread_elements()[0];
            float v1 = acc[i][j].thread_elements()[1];
            if (kFused) {
                v0 = prefill_hidden_activation(v0) * acc2[i][j].thread_elements()[0];
                v1 = prefill_hidden_activation(v1) * acc2[i][j].thread_elements()[1];
            }
            *reinterpret_cast<device vec<OutT, 2>*>(out + j * 8) = vec<OutT, 2>(OutT(v0), OutT(v1));
        }
    }
}

/// act[row, f] = act(x . gate[f]) * (x . up[f]) for every work item's rows,
/// and y[row, n] = x[row] . w[n] (the down projection): one kernel per output
/// tile shape, `prefill_routed_qmm_gate_up_<BM>x<BN>` and
/// `prefill_routed_qmm_<BM>x<BN>`. A work item holds at most BM rows.
#define PREFILL_ROUTED_QMM(BM_, BN_)                                             \
[[kernel, max_total_threads_per_threadgroup(128)]]                               \
kernel void prefill_routed_qmm_gate_up_##BM_##x##BN_(                            \
    device const half* x [[buffer(0)]],                                          \
    device half* y [[buffer(1)]],                                                \
    constant PrefillStreamedRoutedBlobsMSL& routed [[buffer(2)]],                \
    device const PrefillRoutedQMMWork* work [[buffer(3)]],                       \
    constant PrefillRoutedQMMParams& p [[buffer(4)]],                            \
    uint2 tg [[threadgroup_position_in_grid]],                                   \
    ushort lid [[thread_index_in_threadgroup]],                                  \
    ushort sg [[simdgroup_index_in_threadgroup]],                                \
    ushort lane [[thread_index_in_simdgroup]]                                    \
) {                                                                              \
    threadgroup half xs[BM_ * kRoutedQMMLd];                                     \
    threadgroup half ws[BN_ * kRoutedQMMLd];                                     \
    threadgroup half ws2[BN_ * kRoutedQMMLd];                                    \
    const PrefillRoutedQMMWork item = work[tg.y];                                \
    device const uint8_t* expert = routed.blob[item.slot];                       \
    prefill_routed_qmm_body<true, BM_, BN_>(                                     \
        x, y, prefill_qmm_weights(expert, p.w_off, p.s_off, p.b_off),            \
        prefill_qmm_weights(expert, p.w2_off, p.s2_off, p.b2_off),               \
        item, p, tg, lid, sg, lane, xs, ws, ws2);                                \
}                                                                                \
[[kernel, max_total_threads_per_threadgroup(128)]]                               \
kernel void prefill_routed_qmm_##BM_##x##BN_(                                    \
    device const half* x [[buffer(0)]],                                          \
    device half* y [[buffer(1)]],                                                \
    constant PrefillStreamedRoutedBlobsMSL& routed [[buffer(2)]],                \
    device const PrefillRoutedQMMWork* work [[buffer(3)]],                       \
    constant PrefillRoutedQMMParams& p [[buffer(4)]],                            \
    uint2 tg [[threadgroup_position_in_grid]],                                   \
    ushort lid [[thread_index_in_threadgroup]],                                  \
    ushort sg [[simdgroup_index_in_threadgroup]],                                \
    ushort lane [[thread_index_in_simdgroup]]                                    \
) {                                                                              \
    threadgroup half xs[BM_ * kRoutedQMMLd];                                     \
    threadgroup half ws[BN_ * kRoutedQMMLd];                                     \
    const PrefillRoutedQMMWork item = work[tg.y];                                \
    const PrefillQMMWeights w =                                                  \
        prefill_qmm_weights(routed.blob[item.slot], p.w_off, p.s_off, p.b_off);  \
    prefill_routed_qmm_body<false, BM_, BN_>(                                    \
        x, y, w, w, item, p, tg, lid, sg, lane, xs, ws, ws);                     \
}
PREFILL_ROUTED_QMM(32, 32)
PREFILL_ROUTED_QMM(64, 64)
PREFILL_ROUTED_QMM(64, 32)
PREFILL_ROUTED_QMM(32, 64)
#undef PREFILL_ROUTED_QMM

// ---------------------------------------------------------------------------
// Short-branch grouped routed stage (EMONE_SHORT_BRANCH_GROUPED).
//
// The tile path's grouping, built on the GPU from the router's picks so a
// resident short branch needs no readback: pairs sorted by expert (pair order
// within an expert), and one work item per <= `edge` rows of an expert. The
// work list is padded to `work_capacity` with empty items, which the QMM
// wrappers below skip, so the grid can be the worst case.
// ---------------------------------------------------------------------------

constant constexpr uint kShortBranchMaxExperts = 1024;

kernel void short_branch_group_pairs(
    device const uint*                topk_ids      [[buffer(0)]],
    device const half*                topk_weights  [[buffer(1)]],
    device PrefillTokenExpertPairMSL* sorted_pairs  [[buffer(2)]],
    device PrefillRoutedQMMWork*      work          [[buffer(3)]],
    constant uint&                    pair_count    [[buffer(4)]],
    constant uint&                    top_k         [[buffer(5)]],
    constant uint&                    num_experts   [[buffer(6)]],
    constant uint&                    work_capacity [[buffer(7)]],
    constant uint&                    edge          [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]]
) {
    threadgroup uint counts[kShortBranchMaxExperts];
    threadgroup uint pair_off[kShortBranchMaxExperts];
    threadgroup uint item_off[kShortBranchMaxExperts];
    threadgroup uint total_items;
    const uint E = min(num_experts, kShortBranchMaxExperts);
    for (uint e = lid; e < E; e += lsize) {
        uint c = 0u;
        for (uint p = 0u; p < pair_count; ++p) {
            if (min(topk_ids[p], E - 1u) == e) ++c;
        }
        counts[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint pairs = 0u, items = 0u;
        for (uint e = 0u; e < E; ++e) {
            pair_off[e] = pairs;
            item_off[e] = items;
            pairs += counts[e];
            items += (counts[e] + edge - 1u) / edge;
        }
        total_items = items;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lid; e < E; e += lsize) {
        const uint c = counts[e];
        if (c == 0u) continue;
        uint w = pair_off[e];
        for (uint p = 0u; p < pair_count; ++p) {
            if (min(topk_ids[p], E - 1u) != e) continue;
            PrefillTokenExpertPairMSL pair;
            pair.token = p / top_k;
            pair.expert = e;
            pair.rank = p % top_k;
            pair.weight_bits_and_reserved = uint(as_type<ushort>(topk_weights[p]));
            sorted_pairs[w++] = pair;
        }
        const uint n = (c + edge - 1u) / edge;
        for (uint i = 0u; i < n; ++i) {
            PrefillRoutedQMMWork item;
            item.slot = e;
            item.row = pair_off[e] + i * edge;
            item.rows = min(edge, c - i * edge);
            item.pad = 0u;
            if (item_off[e] + i < work_capacity) work[item_off[e] + i] = item;
        }
    }
    for (uint i = total_items + lid; i < work_capacity; i += lsize) {
        PrefillRoutedQMMWork item;
        item.slot = 0u; item.row = 0u; item.rows = 0u; item.pad = 0u;
        work[i] = item;
    }
}

/// One expert's device address, as the resident address table holds it.
struct ShortBranchExpertAddress {
    device const uint8_t* blob;
};

/// `prefill_routed_qmm_*` with the expert reached through the resident
/// address table (indexed by expert id) instead of a tile's 16 bindings, and
/// empty work items skipped. Same body, so the same arithmetic.
#define SHORT_BRANCH_QMM(BM_, BN_)                                               \
[[kernel, max_total_threads_per_threadgroup(128)]]                               \
kernel void short_branch_qmm_gate_up_##BM_##x##BN_(                              \
    device const half* x [[buffer(0)]],                                          \
    device half* y [[buffer(1)]],                                                \
    device const ShortBranchExpertAddress* experts [[buffer(2)]],                \
    device const PrefillRoutedQMMWork* work [[buffer(3)]],                       \
    constant PrefillRoutedQMMParams& p [[buffer(4)]],                            \
    uint2 tg [[threadgroup_position_in_grid]],                                   \
    ushort lid [[thread_index_in_threadgroup]],                                  \
    ushort sg [[simdgroup_index_in_threadgroup]],                                \
    ushort lane [[thread_index_in_simdgroup]]                                    \
) {                                                                              \
    threadgroup half xs[BM_ * kRoutedQMMLd];                                     \
    threadgroup half ws[BN_ * kRoutedQMMLd];                                     \
    threadgroup half ws2[BN_ * kRoutedQMMLd];                                    \
    const PrefillRoutedQMMWork item = work[tg.y];                                \
    if (item.rows == 0u) return;                                                 \
    device const uint8_t* expert = experts[item.slot].blob;                      \
    prefill_routed_qmm_body<true, BM_, BN_>(                                     \
        x, y, prefill_qmm_weights(expert, p.w_off, p.s_off, p.b_off),            \
        prefill_qmm_weights(expert, p.w2_off, p.s2_off, p.b2_off),               \
        item, p, tg, lid, sg, lane, xs, ws, ws2);                                \
}                                                                                \
[[kernel, max_total_threads_per_threadgroup(128)]]                               \
kernel void short_branch_qmm_##BM_##x##BN_(                                      \
    device const half* x [[buffer(0)]],                                          \
    device half* y [[buffer(1)]],                                                \
    device const ShortBranchExpertAddress* experts [[buffer(2)]],                \
    device const PrefillRoutedQMMWork* work [[buffer(3)]],                       \
    constant PrefillRoutedQMMParams& p [[buffer(4)]],                            \
    uint2 tg [[threadgroup_position_in_grid]],                                   \
    ushort lid [[thread_index_in_threadgroup]],                                  \
    ushort sg [[simdgroup_index_in_threadgroup]],                                \
    ushort lane [[thread_index_in_simdgroup]]                                    \
) {                                                                              \
    threadgroup half xs[BM_ * kRoutedQMMLd];                                     \
    threadgroup half ws[BN_ * kRoutedQMMLd];                                     \
    const PrefillRoutedQMMWork item = work[tg.y];                                \
    if (item.rows == 0u) return;                                                 \
    const PrefillQMMWeights w =                                                  \
        prefill_qmm_weights(experts[item.slot].blob, p.w_off, p.s_off, p.b_off); \
    prefill_routed_qmm_body<false, BM_, BN_>(                                    \
        x, y, w, w, item, p, tg, lid, sg, lane, xs, ws, ws);                     \
}
SHORT_BRANCH_QMM(64, 32)
SHORT_BRANCH_QMM(64, 64)
SHORT_BRANCH_QMM(32, 32)
SHORT_BRANCH_QMM(32, 64)
SHORT_BRANCH_QMM(16, 32)
SHORT_BRANCH_QMM(16, 64)
#undef SHORT_BRANCH_QMM

/// The same tile for a dense projection: y[M, N] = x[M, K] . w[N, K]^T, with
/// the scales and biases in their own bindings (`p`'s offsets unused). One
/// kernel per output tile shape, `prefill_dense_qmm_<BM>x<BN>`.
#define PREFILL_DENSE_QMM(BM_, BN_)                                              \
[[kernel, max_total_threads_per_threadgroup(128)]]                               \
kernel void prefill_dense_qmm_##BM_##x##BN_(                                     \
    device const half* x [[buffer(0)]],                                          \
    device half* y [[buffer(1)]],                                                \
    device const uint8_t* weights [[buffer(2)]],                                 \
    constant uint& M [[buffer(3)]],                                              \
    constant PrefillRoutedQMMParams& p [[buffer(4)]],                            \
    device const bfloat* scales [[buffer(5)]],                                   \
    device const bfloat* biases [[buffer(6)]],                                   \
    uint2 tg [[threadgroup_position_in_grid]],                                   \
    ushort lid [[thread_index_in_threadgroup]],                                  \
    ushort sg [[simdgroup_index_in_threadgroup]],                                \
    ushort lane [[thread_index_in_simdgroup]]                                    \
) {                                                                              \
    threadgroup half xs[BM_ * kRoutedQMMLd];                                     \
    threadgroup half ws[BN_ * kRoutedQMMLd];                                     \
    const uint row = tg.y * uint(BM_);                                           \
    if (row >= M) return;                                                        \
    const PrefillRoutedQMMWork item = {0u, row, min(uint(BM_), M - row), 0u};    \
    const PrefillQMMWeights w = {weights, scales, biases};                       \
    prefill_routed_qmm_body<false, BM_, BN_>(                                    \
        x, y, w, w, item, p, tg, lid, sg, lane, xs, ws, ws);                     \
}
PREFILL_DENSE_QMM(32, 32)
PREFILL_DENSE_QMM(64, 32)
PREFILL_DENSE_QMM(32, 64)
PREFILL_DENSE_QMM(64, 64)
// 16-row tiles (the short branch's body shape): a speculative drafter's head
// over at most 16 rows, half the padded rows of a 32-row tile.
PREFILL_DENSE_QMM(16, 32)
PREFILL_DENSE_QMM(16, 64)
#undef PREFILL_DENSE_QMM

/// `prefill_dense_qmm_64x64` with float output: the prefill router's logits,
/// which a top-k and a softmax read next. Half logits round a score near 10
/// to 1/128, coarser than the selection should see.
[[kernel, max_total_threads_per_threadgroup(128)]]
kernel void prefill_dense_qmm_64x64_f32out(
    device const half* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const uint8_t* weights [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant PrefillRoutedQMMParams& p [[buffer(4)]],
    device const bfloat* scales [[buffer(5)]],
    device const bfloat* biases [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half xs[64 * kRoutedQMMLd];
    threadgroup half ws[64 * kRoutedQMMLd];
    const uint row = tg.y * 64u;
    if (row >= M) return;
    const PrefillRoutedQMMWork item = {0u, row, min(64u, M - row), 0u};
    const PrefillQMMWeights w = {weights, scales, biases};
    prefill_routed_qmm_body<false, 64, 64, float>(
        x, y, w, w, item, p, tg, lid, sg, lane, xs, ws, ws);
}

/// The same logits from 32 x 32 tiles, for a chunk of at most 32 rows: twice
/// the threadgroups over half the padded rows. Each logit is the same sum in
/// the same order as the 64 x 64 tile's, so the selection cannot differ.
[[kernel, max_total_threads_per_threadgroup(128)]]
kernel void prefill_dense_qmm_32x32_f32out(
    device const half* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const uint8_t* weights [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant PrefillRoutedQMMParams& p [[buffer(4)]],
    device const bfloat* scales [[buffer(5)]],
    device const bfloat* biases [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half xs[32 * kRoutedQMMLd];
    threadgroup half ws[32 * kRoutedQMMLd];
    const uint row = tg.y * 32u;
    if (row >= M) return;
    const PrefillRoutedQMMWork item = {0u, row, min(32u, M - row), 0u};
    const PrefillQMMWeights w = {weights, scales, biases};
    prefill_routed_qmm_body<false, 32, 32, float>(
        x, y, w, w, item, p, tg, lid, sg, lane, xs, ws, ws);
}

kernel void prefill_routed_gather_rows(
    device const half*                      hidden         [[buffer(0)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs   [[buffer(1)]],
    device half*                            rows           [[buffer(2)]],
    constant uint&                          pair_start     [[buffer(3)]],
    constant uint&                          pair_count     [[buffer(4)]],
    constant uint&                          D              [[buffer(5)]],
    constant uint&                          hidden_stride  [[buffer(6)]],
    uint2                                   gid            [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint i = gid.y;
    if (d >= D || i >= pair_count) return;
    const uint token = sorted_pairs[pair_start + i].token;
    rows[i * D + d] = hidden[token * hidden_stride + d];
}

kernel void prefill_routed_scatter_rows(
    device const half*                      rows           [[buffer(0)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs   [[buffer(1)]],
    device half*                            route_partials [[buffer(2)]],
    constant uint&                          pair_start     [[buffer(3)]],
    constant uint&                          pair_count     [[buffer(4)]],
    constant uint&                          D              [[buffer(5)]],
    constant uint&                          top_k          [[buffer(6)]],
    uint2                                   gid            [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint i = gid.y;
    if (d >= D || i >= pair_count) return;
    const PrefillTokenExpertPairMSL pair = sorted_pairs[pair_start + i];
    route_partials[(pair.token * top_k + pair.rank) * D + d] = rows[i * D + d];
}

kernel void prefill_dequant_affine_qmm_f16_block(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    X      [[buffer(3)]],
    device half*          Y      [[buffer(4)]],
    constant uint&        T      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    constant uint&        K      [[buffer(7)]],
    uint2                 tid    [[thread_position_in_threadgroup]],
    uint2                 tgid   [[threadgroup_position_in_grid]]
) {
    const uint n = tgid.x * 8u + tid.x;
    const uint t = tgid.y * 8u + tid.y;
    if (t >= T || n >= N) return;

    const uint groups = K / kPrefillGroupSize;
    const uint bits = prefill_affine_bits();
    const uint row_bytes = K * bits / 8u;
    device const uint8_t* w_row = W + n * row_bytes;
    device const bfloat* s_row = scales + n * groups;
    device const bfloat* b_row = biases + n * groups;
    device const half* x_row = X + t * K;

    float acc = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = float(s_row[g]);
        const float bias = float(b_row[g]);
        const uint group_base = g * kPrefillGroupSize;
        for (uint kk = 0; kk < kPrefillGroupSize; ++kk) {
            const uint k = group_base + kk;
            const uint q = prefill_affine_value(w_row, k, bits);
            const float w = fma(float(q), scale, bias);
            acc = fma(w, float(x_row[k]), acc);
        }
    }
    Y[t * N + n] = half(acc);
}

static inline void prefill_rope_apply_neox_pair(
    device half* head_ptr,
    uint i,
    uint half_dim,
    uint freq_divisor,
    float position,
    float theta_base
) {
    const float exponent = -float(2u * i) / float(freq_divisor);
    const float freq = pow(theta_base, exponent);
    const float angle = position * freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const uint i0 = i;
    const uint i1 = half_dim + i;
    const float x0 = float(head_ptr[i0]);
    const float x1 = float(head_ptr[i1]);
    head_ptr[i0] = half(x0 * c - x1 * s);
    head_ptr[i1] = half(x0 * s + x1 * c);
}

kernel void prefill_rope_default_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = head_dim / 2u;
    if (i >= half_dim) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

kernel void prefill_rope_proportional_neox_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotated_pairs       [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= rotated_pairs) return;
    if (h >= num_heads) return;

    const uint half_dim = head_dim / 2u;
    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_dim, head_dim,
                                 float(start_position + t), theta_base);
}

// Qwen-style partial RoPE: rotation confined to the first `rotary_dim`
// elements per head, pairing (i, rotary_dim/2 + i), frequency divisor =
// rotary_dim; the remaining elements pass through untouched.
kernel void prefill_rope_neox_subdim_block(
    device half*   data                [[buffer(0)]],
    constant uint& start_position      [[buffer(1)]],
    constant uint& head_dim            [[buffer(2)]],
    constant uint& num_heads           [[buffer(3)]],
    constant uint& token_stride_elems  [[buffer(4)]],
    constant float& theta_base         [[buffer(5)]],
    constant uint& rotary_dim          [[buffer(6)]],
    uint3          gid                 [[thread_position_in_grid]]
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (i >= half_rotary) return;
    if (h >= num_heads) return;

    device half* head_ptr = data + t * token_stride_elems + h * head_dim;
    prefill_rope_apply_neox_pair(head_ptr, i, half_rotary, rotary_dim,
                                 float(start_position + t), theta_base);
}

kernel void prefill_rope_yarn_neox_subdim_block(
    device half* data [[buffer(0)]],
    device const float* inverse_frequencies [[buffer(1)]],
    constant uint& start_position [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& token_stride_elems [[buffer(5)]],
    constant uint& rotary_dim [[buffer(6)]],
    constant float& attention_factor [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint token = gid.z;
    const uint half_rotary = rotary_dim / 2u;
    if (pair >= half_rotary || head >= num_heads) return;
    device half* row = data + token * token_stride_elems + head * head_dim;
    const float angle = float(start_position + token) * inverse_frequencies[pair];
    const float cosine = cos(angle) * attention_factor;
    const float sine = sin(angle) * attention_factor;
    const float x0 = float(row[pair]);
    const float x1 = float(row[half_rotary + pair]);
    row[pair] = half(x0 * cosine - x1 * sine);
    row[half_rotary + pair] = half(x0 * sine + x1 * cosine);
}

struct PrefillAttentionParams {
    uint startPosition;
    uint queryCount;
    uint headDim;
    uint numQHeads;
    uint numKVHeads;
    uint kvValidCount;
    uint slidingWindow;
    uint kvTokenStrideElements;
    uint qTokenStrideElements;
    uint oTokenStrideElements;
    float scale;
    uint kvBits;
    uint kvTokenStrideBytes;
    uint kvValueBytes;
    uint kvGroupSize;
};

static inline float prefill_load_kv(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    constant PrefillAttentionParams& p
) {
    const uint elements_per_row = p.numKVHeads * p.headDim;
    if (p.kvBits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        return float(fp16[physical_position * p.kvTokenStrideElements + flat_element]);
    }
    device const uchar* row = cache + physical_position * p.kvTokenStrideBytes;
    uint quantized;
    if (p.kvBits == 8u) {
        quantized = uint(row[flat_element]);
    } else {
        const uchar packed = row[flat_element / 2u];
        quantized = (flat_element & 1u) == 0u
            ? uint(packed & 0x0fu) : uint(packed >> 4u);
    }
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes);
    device const half* biases = scales + groups;
    const uint group = flat_element / p.kvGroupSize;
    return float(quantized) * float(scales[group]) + float(biases[group]);
}

static inline uint prefill_kv_slot(uint logical) {
    return (is_function_constant_defined(FC_PREFILL_KV_RING_CAP) &&
            FC_PREFILL_KV_RING_CAP != 0u)
        ? (logical % FC_PREFILL_KV_RING_CAP)
        : logical;
}

static inline float prefill_attention_tg_sum(
    float value,
    uint lane,
    uint simd_group,
    uint simdgroups,
    threadgroup float* partial
) {
    float s = simd_sum(value);
    if (lane == 0u) {
        partial[simd_group] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) {
            partial[0] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

/// One key's Q.K with the affine-group work hoisted out of the element loop.
///
/// `prefill_load_kv` is correct but costs two integer divisions and three loads
/// per element, and the scale/bias pair only changes every `kvGroupSize`
/// elements -- two distinct groups for a 128-wide head. Per group this instead
/// computes
///
///     sum_e q_e * (quant_e * s + b)  ==  s * sum_e q_e*quant_e + b * sum_e q_e
///
/// so the scale and bias are applied once per group rather than once per
/// element, and `sum_e q_e` does not depend on the key at all -- the caller
/// precomputes it once per query and passes it in.
static inline float prefill_qsa_dot(
    device const uchar* cache,
    uint phys,
    uint base,
    uint HD,
    threadgroup const half* q_smem,
    threadgroup const float* q_group_sum,
    constant PrefillAttentionParams& p
) {
    if (p.kvBits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        device const half* row = fp16 + phys * p.kvTokenStrideElements + base;
        float dot = 0.0f;
        for (uint e = 0u; e < HD; ++e) { dot = fma(float(q_smem[e]), float(row[e]), dot); }
        return dot;
    }
    device const uchar* row = cache + phys * p.kvTokenStrideBytes;
    const uint elements_per_row = p.numKVHeads * p.headDim;
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes);
    device const half* biases = scales + groups;

    float dot = 0.0f;
    uint e = 0u;
    // Span index, not e / kvGroupSize: the head's base need not sit on a group
    // boundary, in which case the first span is short and every later index
    // would be off by one against the producer.
    uint gi = 0u;
    while (e < HD) {
        const uint flat = base + e;
        const uint group = flat / p.kvGroupSize;
        // How far to the end of this affine group, clamped to the head.
        const uint span = min(HD - e, p.kvGroupSize - (flat % p.kvGroupSize));
        float sq = 0.0f;
        if (p.kvBits == 8u) {
            for (uint i = 0u; i < span; ++i) {
                sq = fma(float(q_smem[e + i]), float(row[flat + i]), sq);
            }
        } else {
            for (uint i = 0u; i < span; ++i) {
                const uint fe = flat + i;
                const uchar packed = row[fe / 2u];
                const uint q = (fe & 1u) == 0u ? uint(packed & 0x0fu) : uint(packed >> 4u);
                sq = fma(float(q_smem[e + i]), float(q), sq);
            }
        }
        // q_group_sum holds sum(q) for the same span, so the bias term is one
        // multiply instead of `span` adds.
        dot = fma(float(scales[group]), sq,
                  fma(float(biases[group]), q_group_sum[gi], dot));
        e += span;
        gi += 1u;
    }
    return dot;
}

constant constexpr uint kPrefillQSATile = 128u;
constant constexpr uint kPrefillQSAMaxHeadDim = 512u;

/// Same result as `attention_prefill_causal_tiled`, arranged so the threadgroup
/// synchronises once per *tile* of keys instead of once per key.
///
/// The original owns one head-dim element per thread and reduces across the
/// threadgroup for every key's dot product: ~2,048 reductions per query per
/// head at the shipped budget, which is what left QSA layers at 6.8x a GDN
/// layer even after the selection was compacted. Here a thread computes one
/// key's dot product end to end -- no reduction at all -- the tile's scores go
/// to threadgroup memory, and the running softmax advances once per tile.
///
/// Traffic is unchanged: phase A reads TILE x headDim of K, phase C reads
/// TILE x headDim of V, exactly as before. Only the barrier count moves, from
/// O(keys) to O(keys / TILE).
kernel void attention_prefill_causal_qsa_tiled(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float s_score[kPrefillQSATile];
    threadgroup uint  s_key[kPrefillQSATile];
    threadgroup half  q_smem[kPrefillQSAMaxHeadDim];
    threadgroup float q_gsum[kPrefillQSAMaxHeadDim / 16u];

    const uint threads = threads3.x;
    const uint d = tid.x;
    const uint HD = p.headDim;
    const bool owns = d < HD;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh / q_per_kv;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, abs_q + 1u);

    device const half* q_row = Q + t * p.qTokenStrideElements + qh * HD;
    for (uint i = d; i < HD; i += threads) { q_smem[i] = q_row[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // sum(q) per affine group: the bias half of every key's dot product, and
    // the same for all of them.
    const uint qBase = kvh * HD;   // K and V are indexed from the kv head
    if (d == 0u) {
        uint e = 0u;
        uint gi = 0u;
        while (e < HD) {
            const uint flat = qBase + e;
            const uint span = min(HD - e, p.kvGroupSize - (flat % p.kvGroupSize));
            float acc_q = 0.0f;
            for (uint i = 0u; i < span; ++i) { acc_q += float(q_smem[e + i]); }
            q_gsum[gi] = acc_q;
            e += span;
            gi += 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    for (uint base = 0u; base < iterations; base += kPrefillQSATile) {
        const uint n = min(kPrefillQSATile, iterations - base);

        // Phase A: one key per thread, whole dot product, no reduction.
        for (uint i = d; i < n; i += threads) {
            const uint step = base + i;
            uint key;
            bool valid;
            if (compacted) {
                key = keepIdx[t * keepIdxStride + step];
                valid = (key >= first && key < last_exclusive);
            } else {
                key = first + step;
                valid = (useKeep == 0u) || (keep[t * keepStride + key] != 0u);
            }
            float dot = 0.0f;
            if (valid) {
                dot = prefill_qsa_dot(K, prefill_kv_slot(key), kvh * HD, HD,
                                      q_smem, q_gsum, p);
            }
            s_key[i] = key;
            // A dropped key must contribute nothing through the softmax, and
            // exp(-inf - m) is exactly zero for any finite running maximum.
            s_score[i] = valid ? dot * p.scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: every thread reads the whole tile from threadgroup memory
        // rather than reducing across threads -- n scratch loads beat a
        // barrier, and it keeps the running softmax identical in every thread.
        float tile_max = -INFINITY;
        for (uint i = 0u; i < n; ++i) { tile_max = max(tile_max, s_score[i]); }
        const float new_max = max(row_max, tile_max);
        // A tile in which every key was dropped leaves new_max at -inf, and
        // exp(-inf - -inf) is NaN rather than 0. Nothing in such a tile can
        // contribute, so carry the running state through untouched. The test
        // is uniform across the threadgroup, so the barrier below is still
        // reached by every thread.
        const bool tileContributes = isfinite(new_max);
        const float old_scale = (row_sum > 0.0f && tileContributes)
            ? fast::exp(row_max - new_max) : (row_sum > 0.0f ? 1.0f : 0.0f);

        // Phase C: accumulate this thread's output element over the tile.
        float tile_sum = 0.0f;
        float a = acc * old_scale;
        for (uint i = 0u; tileContributes && i < n; ++i) {
            const float w = isfinite(s_score[i])
                ? fast::exp(s_score[i] - new_max) : 0.0f;
            tile_sum += w;
            if (owns && w > 0.0f) {
                const uint phys = prefill_kv_slot(s_key[i]);
                a = fma(w, prefill_load_kv(V, phys, kvh * HD + d, p), a);
            }
        }
        acc = a;
        row_sum = row_sum * old_scale + tile_sum;
        if (tileContributes) { row_max = new_max; }
        // s_score/s_key are rewritten next iteration.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStrideElements + qh * HD;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}

constant constexpr uint kPrefillGQAMaxGroup = 16u;
constant constexpr uint kPrefillGQAMaxHeadDim = 256u;
constant constexpr uint kPrefillGQAGroupSums = kPrefillGQAMaxHeadDim / 16u + 1u;
// The per-head kernel's tile, not a free choice: the running softmax rescales at
// every tile boundary, so a different tile size is the same result rounded at
// different points -- one fp16 ULP apart, measured. Byte identity needs these
// equal. Threadgroup memory at 16 heads x 128 keys stays ~18 KB.
constant constexpr uint kPrefillGQATile = kPrefillQSATile;

/// `attention_prefill_causal_qsa_tiled` for every query head of one KV head at
/// once: one threadgroup per (token, KV head) instead of per (token, query head).
///
/// The QSA selection is per token and shared by every head, and the query heads
/// of a KV head read the same K and V rows. Run one threadgroup per query head
/// and each of those rows is fetched and dequantized once per query head -- 12
/// times for Qwen3.8's 24/2 split. Here a row is fetched once per KV head: each
/// V element is loaded once and fed to all the heads' accumulators.
///
/// The arithmetic per (head, key) is the per-head kernel's, in the same order:
/// the same `prefill_qsa_dot`, the same running max, the same weights, the same
/// in-order sums and FMA chains. Only who computes each value changes, so the
/// output is meant to match `attention_prefill_causal_qsa_tiled` exactly.
/// The host dispatches it only for G <= kPrefillGQAMaxGroup query heads per KV
/// head, headDim <= kPrefillGQAMaxHeadDim, no KV ring, and at least G threads.
kernel void attention_prefill_causal_qsa_gqa(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint kvh = tg.y;
    if (t >= p.queryCount || kvh >= p.numKVHeads) return;

    threadgroup half  q_smem[kPrefillGQAMaxGroup * kPrefillGQAMaxHeadDim];
    threadgroup float q_gsum[kPrefillGQAMaxGroup * kPrefillGQAGroupSums];
    threadgroup float s_score[kPrefillGQAMaxGroup * kPrefillGQATile];
    threadgroup uint  s_key[kPrefillGQATile];
    threadgroup float s_row_max[kPrefillGQAMaxGroup];
    threadgroup float s_row_sum[kPrefillGQAMaxGroup];
    threadgroup float s_new_max[kPrefillGQAMaxGroup];
    threadgroup float s_old_scale[kPrefillGQAMaxGroup];
    threadgroup uint  s_contributes[kPrefillGQAMaxGroup];

    const uint threads = threads3.x;
    const uint d = tid.x;
    const uint HD = p.headDim;
    const bool owns = d < HD;
    const uint G = p.numQHeads / p.numKVHeads;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, abs_q + 1u);

    // The G query rows of this KV head, head-major in threadgroup memory.
    for (uint g = 0u; g < G; ++g) {
        device const half* q_row = Q + t * p.qTokenStrideElements + (kvh * G + g) * HD;
        for (uint i = d; i < HD; i += threads) { q_smem[g * HD + i] = q_row[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Per head, sum(q) per affine group -- the same spans, in the same order, as
    // the per-head kernel's thread 0 -- and the head's softmax state.
    const uint qBase = kvh * HD;
    if (d < G) {
        const uint g = d;
        uint e = 0u;
        uint gi = 0u;
        while (e < HD) {
            const uint flat = qBase + e;
            const uint span = min(HD - e, p.kvGroupSize - (flat % p.kvGroupSize));
            float acc_q = 0.0f;
            for (uint i = 0u; i < span; ++i) { acc_q += float(q_smem[g * HD + e + i]); }
            q_gsum[g * kPrefillGQAGroupSums + gi] = acc_q;
            e += span;
            gi += 1u;
        }
        s_row_max[g] = -INFINITY;
        s_row_sum[g] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);

    // This thread's output element for every head; unrolled to the fixed
    // maximum so the array stays in registers.
    float acc[kPrefillGQAMaxGroup];
    for (uint g = 0u; g < kPrefillGQAMaxGroup; ++g) { acc[g] = 0.0f; }

    for (uint base = 0u; base < iterations; base += kPrefillGQATile) {
        const uint n = min(kPrefillGQATile, iterations - base);

        // Phase A: one (head, key) dot product per step, whole, no reduction.
        for (uint idx = d; idx < G * n; idx += threads) {
            const uint g = idx / n;
            const uint i = idx - g * n;
            const uint step = base + i;
            uint key;
            bool valid;
            if (compacted) {
                key = keepIdx[t * keepIdxStride + step];
                valid = (key >= first && key < last_exclusive);
            } else {
                key = first + step;
                valid = (useKeep == 0u) || (keep[t * keepStride + key] != 0u);
            }
            float dot = 0.0f;
            if (valid) {
                dot = prefill_qsa_dot(K, prefill_kv_slot(key), kvh * HD, HD,
                                      q_smem + g * HD,
                                      q_gsum + g * kPrefillGQAGroupSums, p);
            }
            if (g == 0u) { s_key[i] = key; }
            s_score[g * kPrefillGQATile + i] = valid ? dot * p.scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: each head's tile maximum and rescale, by one thread per head.
        if (d < G) {
            const uint g = d;
            threadgroup const float* scores = s_score + g * kPrefillGQATile;
            float tile_max = -INFINITY;
            for (uint i = 0u; i < n; ++i) { tile_max = max(tile_max, scores[i]); }
            const float row_max = s_row_max[g];
            const float row_sum = s_row_sum[g];
            const float new_max = max(row_max, tile_max);
            // As in the per-head kernel: a tile where every key was dropped
            // leaves new_max at -inf; carry the state through untouched.
            const bool contributes = isfinite(new_max);
            s_new_max[g] = new_max;
            s_old_scale[g] = (row_sum > 0.0f && contributes)
                ? fast::exp(row_max - new_max) : (row_sum > 0.0f ? 1.0f : 0.0f);
            s_contributes[g] = contributes ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C: the weights, once per (head, key), in place of the scores.
        for (uint idx = d; idx < G * n; idx += threads) {
            const uint g = idx / n;
            const uint i = idx - g * n;
            const float s = s_score[g * kPrefillGQATile + i];
            s_score[g * kPrefillGQATile + i] =
                (s_contributes[g] != 0u && isfinite(s)) ? fast::exp(s - s_new_max[g]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase D: each head's running sum, summed in key order as before...
        if (d < G) {
            const uint g = d;
            if (s_contributes[g] != 0u) {
                float tile_sum = 0.0f;
                for (uint i = 0u; i < n; ++i) { tile_sum += s_score[g * kPrefillGQATile + i]; }
                s_row_sum[g] = s_row_sum[g] * s_old_scale[g] + tile_sum;
                s_row_max[g] = s_new_max[g];
            } else {
                s_row_sum[g] = s_row_sum[g] * s_old_scale[g] + 0.0f;
            }
        }
        // ...and each thread's output element for every head, one V load per key.
        for (uint g = 0u; g < kPrefillGQAMaxGroup; ++g) {
            if (g < G) { acc[g] = acc[g] * s_old_scale[g]; }
        }
        if (owns) {
            for (uint i = 0u; i < n; ++i) {
                const uint phys = prefill_kv_slot(s_key[i]);
                const float v = prefill_load_kv(V, phys, kvh * HD + d, p);
                for (uint g = 0u; g < kPrefillGQAMaxGroup; ++g) {
                    if (g < G && s_contributes[g] != 0u) {
                        const float w = s_score[g * kPrefillGQATile + i];
                        if (w > 0.0f) { acc[g] = fma(w, v, acc[g]); }
                    }
                }
            }
        }
        // s_score/s_key are rewritten next tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (owns) {
        for (uint g = 0u; g < kPrefillGQAMaxGroup; ++g) {
            if (g < G) {
                device half* out_row = O + t * p.oTokenStrideElements + (kvh * G + g) * HD;
                const float row_sum = s_row_sum[g];
                out_row[d] = row_sum > 0.0f ? half(acc[g] / row_sum) : half(0.0f);
            }
        }
    }
}

// ---- QSA grouped attention on the simdgroup matrix units ------------------
//
// `attention_prefill_causal_qsa_gqa` does its G x keys x HD products one FMA at
// a time: ~0.2 TFLOPS on an M1 Max, the largest role of a Qwen3.8 prefill. Per
// (token, KV head) the work is a small attention: Q [G x HD] against the
// selected keys. Here Q is padded to 16 rows and held in registers, split over
// four simdgroups by quarter of the head dimension; per tile of 16 selected
// keys the keys are dequantized into threadgroup memory, the scores come off the
// matrix units as four partial products summed in a fixed order, the online
// softmax runs per head exactly as in the grouped kernel, the values replace the
// keys in the same buffer, and P . V accumulates on the matrix units, each
// simdgroup owning a quarter of the output columns. A head whose running max
// rises has its output rows rescaled by a diagonal matrix product, so nothing
// depends on how a simdgroup matrix spreads over its lanes. HD must be 256.
constant constexpr uint kPrefillQSAMmaKeys = 16u;
constant constexpr uint kPrefillQSAMmaHD = 256u;
constant constexpr uint kPrefillQSAMmaRows = 16u;
constant constexpr uint kPrefillQSAMmaThreads = 128u;

[[kernel, max_total_threads_per_threadgroup(128)]]
kernel void attention_prefill_causal_qsa_gqa_mma(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint t = tg.x;
    const uint kvh = tg.y;
    if (t >= p.queryCount || kvh >= p.numKVHeads) return;

    // Q staging at the start, the K then V tile each step, O staging at the end.
    threadgroup float kv[kPrefillQSAMmaKeys * kPrefillQSAMmaHD];
    threadgroup float spart[4u * kPrefillQSAMmaRows * kPrefillQSAMmaKeys];
    threadgroup float pw[kPrefillQSAMmaRows * kPrefillQSAMmaKeys];
    threadgroup float diag[2u * 64u];
    threadgroup uint  s_key[kPrefillQSAMmaKeys];
    threadgroup uint  s_valid[kPrefillQSAMmaKeys];
    threadgroup float s_row_max[kPrefillQSAMmaRows];
    threadgroup float s_row_sum[kPrefillQSAMmaRows];
    threadgroup uint  s_rescale;

    const uint HD = kPrefillQSAMmaHD;
    const uint G = p.numQHeads / p.numKVHeads;
    const uint quarter = sg * (HD / 4u);
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, abs_q + 1u);
    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);

    // Q rows (G real, the rest zero) through threadgroup memory into registers.
    for (uint i = lid; i < kPrefillQSAMmaRows * HD; i += kPrefillQSAMmaThreads) {
        const uint r = i / HD;
        const uint d = i % HD;
        kv[i] = r < G ? float(Q[t * p.qTokenStrideElements + (kvh * G + r) * HD + d]) : 0.0f;
    }
    for (uint i = lid; i < 2u * 64u; i += kPrefillQSAMmaThreads) { diag[i] = 0.0f; }
    if (lid < kPrefillQSAMmaRows) {
        s_row_max[lid] = -INFINITY;
        s_row_sum[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[2][8];
    for (uint rb = 0u; rb < 2u; ++rb) {
        for (uint kb = 0u; kb < 8u; ++kb) {
            simdgroup_load(qf[rb][kb], kv + (rb * 8u) * HD + quarter + kb * 8u, HD);
        }
    }
    simdgroup_float8x8 of[2][8];
    for (uint rb = 0u; rb < 2u; ++rb) {
        for (uint cb = 0u; cb < 8u; ++cb) {
            of[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < iterations; base += kPrefillQSAMmaKeys) {
        const uint n = min(kPrefillQSAMmaKeys, iterations - base);
        if (lid < kPrefillQSAMmaKeys) {
            const uint i = lid;
            uint key = 0u;
            bool valid = false;
            if (i < n) {
                const uint step = base + i;
                if (compacted) {
                    key = keepIdx[t * keepIdxStride + step];
                    valid = (key >= first && key < last_exclusive);
                } else {
                    key = first + step;
                    valid = (useKeep == 0u) || (keep[t * keepStride + key] != 0u);
                }
            }
            s_key[i] = key;
            s_valid[i] = valid ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keys, dequantized once per KV head.
        for (uint i = lid; i < kPrefillQSAMmaKeys * HD; i += kPrefillQSAMmaThreads) {
            const uint j = i / HD;
            kv[i] = s_valid[j] != 0u
                ? prefill_load_kv(K, prefill_kv_slot(s_key[j]), kvh * HD + i % HD, p)
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // This simdgroup's quarter of every (head, key) score.
        simdgroup_float8x8 sacc[2][2];
        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 2u; ++cb) {
                sacc[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint kb = 0u; kb < 8u; ++kb) {
            for (uint cb = 0u; cb < 2u; ++cb) {
                simdgroup_float8x8 kf;
                // [d][key]: the key rows, loaded transposed.
                simdgroup_load(kf, kv + (cb * 8u) * HD + quarter + kb * 8u, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc[0][cb], qf[0][kb], kf, sacc[0][cb]);
                simdgroup_multiply_accumulate(sacc[1][cb], qf[1][kb], kf, sacc[1][cb]);
            }
        }
        threadgroup float* mine = spart + sg * (kPrefillQSAMmaRows * kPrefillQSAMmaKeys);
        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 2u; ++cb) {
                simdgroup_store(
                    sacc[rb][cb], mine + (rb * 8u) * kPrefillQSAMmaKeys + cb * 8u,
                    kPrefillQSAMmaKeys);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The keys are done: values into the same buffer, and the four partial
        // scores summed in a fixed order.
        for (uint i = lid; i < kPrefillQSAMmaKeys * HD; i += kPrefillQSAMmaThreads) {
            const uint j = i / HD;
            kv[i] = s_valid[j] != 0u
                ? prefill_load_kv(V, prefill_kv_slot(s_key[j]), kvh * HD + i % HD, p)
                : 0.0f;
        }
        for (uint i = lid; i < kPrefillQSAMmaRows * kPrefillQSAMmaKeys; i += kPrefillQSAMmaThreads) {
            const uint r = i / kPrefillQSAMmaKeys;
            const uint c = i % kPrefillQSAMmaKeys;
            const uint slab = kPrefillQSAMmaRows * kPrefillQSAMmaKeys;
            const float dot = ((spart[i] + spart[slab + i]) + spart[2u * slab + i]) + spart[3u * slab + i];
            const bool valid = r < G && c < n && s_valid[c] != 0u;
            pw[i] = valid ? dot * p.scale : -INFINITY;
        }
        if (lid == 0u) { s_rescale = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The grouped kernel's online softmax, one thread per head row.
        if (lid < kPrefillQSAMmaRows) {
            const uint r = lid;
            threadgroup float* row = pw + r * kPrefillQSAMmaKeys;
            float old_scale = 1.0f;
            if (r < G) {
                float tile_max = -INFINITY;
                for (uint c = 0u; c < kPrefillQSAMmaKeys; ++c) { tile_max = max(tile_max, row[c]); }
                const float row_max = s_row_max[r];
                const float row_sum = s_row_sum[r];
                const float new_max = max(row_max, tile_max);
                const bool contributes = isfinite(new_max);
                old_scale = (row_sum > 0.0f && contributes)
                    ? fast::exp(row_max - new_max) : (row_sum > 0.0f ? 1.0f : 0.0f);
                float tile_sum = 0.0f;
                for (uint c = 0u; c < kPrefillQSAMmaKeys; ++c) {
                    const float w = (contributes && isfinite(row[c])) ? fast::exp(row[c] - new_max) : 0.0f;
                    row[c] = w;
                    tile_sum += w;
                }
                s_row_sum[r] = row_sum * old_scale + (contributes ? tile_sum : 0.0f);
                if (contributes) { s_row_max[r] = new_max; }
                if (old_scale != 1.0f) { s_rescale = 1u; }
            } else {
                for (uint c = 0u; c < kPrefillQSAMmaKeys; ++c) { row[c] = 0.0f; }
            }
            diag[(r / 8u) * 64u + (r % 8u) * 9u] = old_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(old_scale) . O where any head's max rose, then O += P . V
        // over this simdgroup's quarter of the columns.
        if (s_rescale != 0u) {
            for (uint rb = 0u; rb < 2u; ++rb) {
                simdgroup_float8x8 dm;
                simdgroup_load(dm, diag + rb * 64u, 8u);
                for (uint cb = 0u; cb < 8u; ++cb) {
                    simdgroup_float8x8 scaled;
                    simdgroup_multiply(scaled, dm, of[rb][cb]);
                    of[rb][cb] = scaled;
                }
            }
        }
        for (uint kb = 0u; kb < 2u; ++kb) {
            simdgroup_float8x8 p0;
            simdgroup_float8x8 p1;
            simdgroup_load(p0, pw + 0u * kPrefillQSAMmaKeys + kb * 8u, kPrefillQSAMmaKeys);
            simdgroup_load(p1, pw + 8u * kPrefillQSAMmaKeys + kb * 8u, kPrefillQSAMmaKeys);
            for (uint cb = 0u; cb < 8u; ++cb) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, kv + (kb * 8u) * HD + quarter + cb * 8u, HD);
                simdgroup_multiply_accumulate(of[0][cb], p0, vf, of[0][cb]);
                simdgroup_multiply_accumulate(of[1][cb], p1, vf, of[1][cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint rb = 0u; rb < 2u; ++rb) {
        for (uint cb = 0u; cb < 8u; ++cb) {
            simdgroup_store(of[rb][cb], kv + (rb * 8u) * HD + quarter + cb * 8u, HD);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < G * HD; i += kPrefillQSAMmaThreads) {
        const uint r = i / HD;
        const uint d = i % HD;
        const float row_sum = s_row_sum[r];
        O[t * p.oTokenStrideElements + (kvh * G + r) * HD + d] =
            row_sum > 0.0f ? half(kv[r * HD + d] / row_sum) : half(0.0f);
    }
}

// ---- QSA attention as masked dense flash tiles -----------------------------
//
// The grouped QSA kernels above run one small attention per (token, KV head),
// gathering that token's 2,048 selected keys: every key is read and dequantized
// once per *token*, and the products come 16 keys at a time. At 16.9K tokens
// that was 3.1 s per layer on an M1 Max. Here a threadgroup takes 8
// consecutive tokens and every query head of one KV head (one simdgroup per
// head, its 8 tokens as matrix rows) and walks the keys in tiles of 16, as a
// dense flash attention would, with each token's selection applied as a mask:
// a key a token did not select scores -inf, which contributes exactly zero.
// Each K/V tile is dequantized once for all G x 8 rows, and a key tile that
// none of the 8 tokens kept is skipped outright (`qsa_flash_tile_flags`, one
// byte per (row tile, key tile)). QSA selections are scattered in 4-key
// blocks, so 8-token tiles touch ~2/3 of the causal triangle's key tiles on a
// 16.9K Qwen3.8 prompt (32-token tiles: ~5/6). Same keys and softmax as the
// gathered kernels; another sum order, and K/V held in half, so the output
// differs by rounding. HD must be 256, G at most 16.
/// Eight consecutive cache elements from `flat_element` (a multiple of 8,
/// inside one quantization group), into registers: the same arithmetic as
/// `prefill_load_kv`, with the group's scale and bias read once, and int8
/// read as two 4-byte words (`flat_element` is a multiple of 8 and the row
/// stride a multiple of 4).
static inline void prefill_dequant_kv8(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    constant PrefillAttentionParams& p,
    thread half* out
) {
    if (p.kvBits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache)
            + physical_position * p.kvTokenStrideElements + flat_element;
        for (uint e = 0u; e < 8u; ++e) { out[e] = fp16[e]; }
        return;
    }
    device const uchar* row = cache + physical_position * p.kvTokenStrideBytes;
    const uint elements_per_row = p.numKVHeads * p.headDim;
    const uint groups = (elements_per_row + p.kvGroupSize - 1u) / p.kvGroupSize;
    device const half* scales = reinterpret_cast<device const half*>(row + p.kvValueBytes);
    const uint group = flat_element / p.kvGroupSize;
    const float scale = float(scales[group]);
    const float bias = float(scales[groups + group]);
    if (p.kvBits == 8u) {
        device const uchar4* src = reinterpret_cast<device const uchar4*>(row + flat_element);
        const half4 a = half4(float4(src[0]) * scale + bias);
        const half4 b = half4(float4(src[1]) * scale + bias);
        for (uint e = 0u; e < 4u; ++e) { out[e] = a[e]; out[4u + e] = b[e]; }
    } else {
        for (uint e = 0u; e < 4u; ++e) {
            const uchar packed = row[flat_element / 2u + e];
            out[2u * e] = half(float(packed & 0x0fu) * scale + bias);
            out[2u * e + 1u] = half(float(packed >> 4u) * scale + bias);
        }
    }
}

constant constexpr uint kQSAFlashRows = 8u;
constant constexpr uint kQSAFlashKeys = 16u;
constant constexpr uint kQSAFlashHD = 256u;

/// flags[rowTile * keyTiles + keyTile] = 1 when any of the row tile's rows
/// keeps any key of the key tile. Rows index the dispatch, as the mask does.
kernel void qsa_flash_tile_flags(
    device const uchar* keep [[buffer(0)]],
    constant uint& keepStride [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    device uchar* flags [[buffer(3)]],
    constant uint& keyTiles [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kt = gid.x;
    const uint rt = gid.y;
    if (kt >= keyTiles) return;
    const uint r0 = rt * kQSAFlashRows;
    const uint r1 = min(r0 + kQSAFlashRows, rows);
    const uint k0 = kt * kQSAFlashKeys;
    const uint k1 = min(k0 + kQSAFlashKeys, keepStride);
    uchar any = 0;
    for (uint r = r0; r < r1 && any == 0; ++r) {
        device const uchar* row = keep + ulong(r) * keepStride;
        for (uint c = k0; c < k1; ++c) { any |= row[c]; }
    }
    flags[rt * keyTiles + kt] = any != 0 ? 1 : 0;
}

// Packed mode: instead of skipping whole 16-key tiles, a row tile walks the
// union of the 4-key blocks its 8 rows selected (QSA selects in 4-key
// blocks), four blocks to a 16-key tile (`qsa_flash_group_blocks` lists them,
// ascending). On a 16.9K Qwen3.8 prompt that is ~0.42 of the dense causal
// work against ~0.65 for the 16-key tiles. The K/V staging reads each key row
// by index either way, so a gathered tile costs what a contiguous one does.
constant bool FC_QSA_FLASH_PACKED [[function_constant(111)]];
constant constexpr uint kQSABlockKeys = 4u;

/// blocks[rowTile * listStride + i]: the i-th 4-key block (ascending) any of
/// the row tile's rows keeps; counts[rowTile]: how many.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void qsa_flash_group_blocks(
    device const uchar* keep [[buffer(0)]],
    constant uint& keepStride [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    device uint* blocks [[buffer(3)]],
    constant uint& listStride [[buffer(4)]],
    device uint* counts [[buffer(5)]],
    uint rt [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint chunkCount[256];
    const uint r0 = rt * kQSAFlashRows;
    const uint r1 = min(r0 + kQSAFlashRows, rows);
    const uint nb = (keepStride + kQSABlockKeys - 1u) / kQSABlockKeys;
    const uint per = (nb + 255u) / 256u;
    const uint b0 = min(tid * per, nb);
    const uint b1 = min(b0 + per, nb);
    uint mine = 0;
    for (uint b = b0; b < b1; ++b) {
        uchar any = 0;
        const uint k0 = b * kQSABlockKeys;
        const uint k1 = min(k0 + kQSABlockKeys, keepStride);
        for (uint r = r0; r < r1 && any == 0; ++r) {
            device const uchar* row = keep + ulong(r) * keepStride;
            for (uint k = k0; k < k1; ++k) { any |= row[k]; }
        }
        mine += any != 0 ? 1u : 0u;
    }
    chunkCount[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        for (uint i = 0; i < 256u; ++i) { const uint c = chunkCount[i]; chunkCount[i] = run; run += c; }
        counts[rt] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = chunkCount[tid];
    device uint* out = blocks + ulong(rt) * listStride;
    for (uint b = b0; b < b1; ++b) {
        uchar any = 0;
        const uint k0 = b * kQSABlockKeys;
        const uint k1 = min(k0 + kQSABlockKeys, keepStride);
        for (uint r = r0; r < r1 && any == 0; ++r) {
            device const uchar* row = keep + ulong(r) * keepStride;
            for (uint k = k0; k < k1; ++k) { any |= row[k]; }
        }
        if (any != 0) { out[at++] = b; }
    }
}

/// Q in the flash kernel's fragment order: for each 8-row tile and query
/// head, 32 8x8 blocks of 64 consecutive halves (rows of 8 head-dim
/// elements), zero past the last row. One fragment is one 128-byte line,
/// where the row-major Q puts its 8 rows a whole token stride apart.
kernel void qsa_flash_pack_q(
    device const half* Q [[buffer(0)]],
    device half4* packedQ [[buffer(1)]],
    constant PrefillAttentionParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    // One thread per 4 halves: index = ((rt * heads + h) * 32 + kb) * 16 + quad.
    const uint quad = gid % 16u;
    const uint kb = (gid / 16u) % 32u;
    const uint h = (gid / 512u) % p.numQHeads;
    const uint rt = gid / (512u * p.numQHeads);
    const uint row = rt * kQSAFlashRows + quad / 2u;
    if (rt * kQSAFlashRows >= p.queryCount) return;
    half4 v = half4(0);
    if (row < p.queryCount) {
        v = *reinterpret_cast<device const half4*>(
            Q + ulong(row) * p.qTokenStrideElements + h * kQSAFlashHD + kb * 8u + (quad % 2u) * 4u);
    }
    packedQ[gid] = v;
}

[[kernel, max_total_threads_per_threadgroup(512)]]
kernel void attention_prefill_qsa_masked_flash(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    device const uchar* keep [[buffer(5)]],
    constant uint& keepStride [[buffer(6)]],
    device const uchar* flags [[buffer(7)]],
    constant uint& keyTiles [[buffer(8)]],
    constant uint& causalOnly [[buffer(9)]],
    device const uint* blockCounts [[buffer(10)]],
    device const half* packedQ [[buffer(11)]],
    constant uint& splitTiles [[buffer(12)]],
    device float* partialO [[buffer(13)]],
    device float* partialML [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    // causalOnly: no selection -- plain causal attention, every key up to the
    // row's own position kept; `keep` and `flags` are not read, and
    // `keepStride` is the visible key count.
    const uint HD = kQSAFlashHD;
    const uint threads = simdgroups * 32u;
    const uint rt = tg.x;
    const uint kvh = tg.y;
    const uint G = p.numQHeads / p.numKVHeads;
    const uint h = kvh * G + sg;
    const uint q0 = rt * kQSAFlashRows;
    if (q0 >= p.queryCount || kvh >= p.numKVHeads) return;

    // K staged transposed, [d][key], so the score product loads it without
    // a transposing simdgroup_load; V as it comes, [key][d].
    threadgroup half ks[kQSAFlashHD * kQSAFlashKeys];
    threadgroup half vs[kQSAFlashKeys * kQSAFlashHD];
    threadgroup uchar maskTile[kQSAFlashRows * kQSAFlashKeys];

    // Q is not held: its 32 fragments plus O's 32 float ones per head are
    // more registers than the products can afford (holding them measured
    // ~25% slower). Each step reads them from `qsa_flash_pack_q`'s copy,
    // one cache line per fragment, through the L1.
    device const half* qpacked = packedQ + (ulong(rt) * p.numQHeads + h) * (HD * kQSAFlashRows);
    simdgroup_float8x8 of[kQSAFlashHD / 8u];
    _Pragma("clang loop unroll(full)")
    for (uint cb = 0u; cb < HD / 8u; ++cb) {
        of[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // This lane's place in an 8x8 matrix: elements 0 and 1 are (fm, fn) and
    // (fm, fn + 1). The lanes sharing row fm differ in lane bits 0 and 3.
    const uint qid = lane / 4u;
    const uint fm = (qid & 4u) + (lane / 2u) % 4u;
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint row = q0 + fm;
    const bool rowLive = row < p.queryCount;
    float m = -INFINITY;
    float l = 0.0f;

    const uint lastRow = min(q0 + kQSAFlashRows, p.queryCount) - 1u;
    const uint visibleEnd = min(p.startPosition + lastRow + 1u, keepStride);
    const uint tileEnd = min((visibleEnd + kQSAFlashKeys - 1u) / kQSAFlashKeys, keyTiles);
    device const uchar* tileFlags = flags + ulong(rt) * keyTiles;

    // Packed: `flags` is this row tile's block list and `keyTiles` its stride.
    const bool packed = is_function_constant_defined(FC_QSA_FLASH_PACKED) && FC_QSA_FLASH_PACKED;
    const uint packedBlocks = packed ? blockCounts[rt] : 0u;
    device const uint* blockList = reinterpret_cast<device const uint*>(flags) + ulong(rt) * keyTiles;
    const uint walkEnd = packed ? (packedBlocks + 3u) / 4u : tileEnd;
    // Key split (`splitTiles` > 0, causal mode only): this threadgroup walks
    // key tiles [tg.z * splitTiles, (tg.z + 1) * splitTiles) and leaves its
    // unnormalised partial for `qsa_flash_split_merge`. With no split the
    // range is the whole walk, the same tiles in the same order as before.
    const uint loopStart = splitTiles > 0u ? min(tg.z * splitTiles, walkEnd) : 0u;
    const uint loopEnd = splitTiles > 0u ? min(loopStart + splitTiles, walkEnd) : walkEnd;
    // Key j of this step's 16-key tile, or ~0 past the end of a packed list.
    auto tileKey = [&](uint kt, uint j) -> uint {
        if (!packed) return kt * kQSAFlashKeys + j;
        const uint slot = kt * 4u + j / kQSABlockKeys;
        return slot < packedBlocks ? blockList[slot] * kQSABlockKeys + j % kQSABlockKeys : 0xFFFFFFFFu;
    };

    for (uint kt = loopStart; kt < loopEnd; ++kt) {
        if (!packed && causalOnly == 0u && tileFlags[kt] == 0) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint task = lid; task < 2u * kQSAFlashKeys * HD / 8u; task += threads) {
            const bool isValue = task >= kQSAFlashKeys * HD / 8u;
            const uint i = (isValue ? task - kQSAFlashKeys * HD / 8u : task) * 8u;
            const uint key = tileKey(kt, i / HD);
            half v8[8];
            if (key < p.kvValidCount) {
                prefill_dequant_kv8(isValue ? V : K, key, kvh * HD + i % HD, p, v8);
            } else {
                for (uint e = 0u; e < 8u; ++e) { v8[e] = half(0); }
            }
            if (isValue) {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(vs + i);
                dst[0] = half4(v8[0], v8[1], v8[2], v8[3]);
                dst[1] = half4(v8[4], v8[5], v8[6], v8[7]);
            } else {
                const uint j = i / HD;
                const uint d0 = i % HD;
                for (uint e = 0u; e < 8u; ++e) { ks[(d0 + e) * kQSAFlashKeys + j] = v8[e]; }
            }
        }
        if (lid < kQSAFlashRows * kQSAFlashKeys) {
            const uint r = q0 + lid / kQSAFlashKeys;
            const uint key = tileKey(kt, lid % kQSAFlashKeys);
            maskTile[lid] = (r < p.queryCount && key < keepStride)
                ? (causalOnly != 0u ? uchar(key <= p.startPosition + r)
                                    : keep[ulong(r) * keepStride + key])
                : uchar(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= G) continue;

        // Scores in 4 partial sums per 8-key block, so the matrix units are
        // not waiting out one 32-deep chain of dependent products.
        simdgroup_float8x8 part[4][2];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            part[j][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            part[j][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("clang loop unroll(full)")
        for (uint kb = 0u; kb < HD / 8u; ++kb) {
            simdgroup_half8x8 qk;
            simdgroup_load(qk, qpacked + kb * 64u, 8u);
            _Pragma("clang loop unroll(full)")
            for (uint cb = 0u; cb < 2u; ++cb) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, ks + (kb * 8u) * kQSAFlashKeys + cb * 8u, kQSAFlashKeys);
                simdgroup_multiply_accumulate(part[kb % 4u][cb], qk, kf, part[kb % 4u][cb]);
            }
        }
        simdgroup_float8x8 sacc[2];
        _Pragma("clang loop unroll(full)")
        for (uint cb = 0u; cb < 2u; ++cb) {
            sacc[cb] = part[0][cb];
            _Pragma("clang loop unroll(full)")
            for (uint j = 1u; j < 4u; ++j) {
                sacc[cb].thread_elements()[0] += part[j][cb].thread_elements()[0];
                sacc[cb].thread_elements()[1] += part[j][cb].thread_elements()[1];
            }
        }

        // Mask, then this row's online softmax over the tile.
        float s[4];
        float tileMax = -INFINITY;
        _Pragma("clang loop unroll(full)")
        for (uint e = 0u; e < 4u; ++e) {
            const uint col = (e / 2u) * 8u + fn + (e % 2u);
            const bool kept = maskTile[fm * kQSAFlashKeys + col] != 0;
            const float v = sacc[e / 2u].thread_elements()[e % 2u];
            s[e] = kept ? v * p.scale : -INFINITY;
            tileMax = max(tileMax, s[e]);
        }
        tileMax = max(tileMax, simd_shuffle_xor(tileMax, 1));
        tileMax = max(tileMax, simd_shuffle_xor(tileMax, 8));
        const float newMax = max(m, tileMax);
        float factor = 1.0f;
        float tileSum = 0.0f;
        if (isfinite(newMax)) {
            factor = isfinite(m) ? fast::exp(m - newMax) : 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint e = 0u; e < 4u; ++e) {
                const float w = isfinite(s[e]) ? fast::exp(s[e] - newMax) : 0.0f;
                sacc[e / 2u].thread_elements()[e % 2u] = w;
                tileSum += w;
            }
            m = newMax;
        } else {
            // Nothing kept yet on this row: zero only this lane's elements,
            // the other rows of the matrices belong to other lanes.
            _Pragma("clang loop unroll(full)")
            for (uint e = 0u; e < 4u; ++e) { sacc[e / 2u].thread_elements()[e % 2u] = 0.0f; }
        }
        tileSum += simd_shuffle_xor(tileSum, 1);
        tileSum += simd_shuffle_xor(tileSum, 8);
        l = l * factor + tileSum;
        _Pragma("clang loop unroll(full)")
        for (uint cb = 0u; cb < HD / 8u; ++cb) {
            of[cb].thread_elements()[0] *= factor;
            of[cb].thread_elements()[1] *= factor;
        }
        _Pragma("clang loop unroll(full)")
        for (uint cb = 0u; cb < HD / 8u; ++cb) {
            _Pragma("clang loop unroll(full)")
            for (uint kb = 0u; kb < 2u; ++kb) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, vs + (kb * 8u) * HD + cb * 8u, HD);
                simdgroup_multiply_accumulate(of[cb], sacc[kb], vf, of[cb]);
            }
        }
    }

    if (splitTiles > 0u) {
        if (rowLive && sg < G) {
            // [split][row][query head]: the accumulator as it stands, and this
            // row's running max and sum, written once (the lane with fn 0).
            const ulong slot = (ulong(tg.z) * p.queryCount + row) * p.numQHeads + h;
            device float* po = partialO + slot * HD;
            _Pragma("clang loop unroll(full)")
            for (uint cb = 0u; cb < HD / 8u; ++cb) {
                po[cb * 8u + fn] = of[cb].thread_elements()[0];
                po[cb * 8u + fn + 1u] = of[cb].thread_elements()[1];
            }
            if (fn == 0u) {
                partialML[slot * 2u] = m;
                partialML[slot * 2u + 1u] = l;
            }
        }
        return;
    }

    if (rowLive && sg < G) {
        device half* out = O + ulong(row) * p.oTokenStrideElements + h * HD;
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint cb = 0u; cb < HD / 8u; ++cb) {
            out[cb * 8u + fn] = half(of[cb].thread_elements()[0] * inv);
            out[cb * 8u + fn + 1u] = half(of[cb].thread_elements()[1] * inv);
        }
    }
}

/// Combines `attention_prefill_qsa_masked_flash`'s key-split partials: for
/// each (row, query head), M = max over splits of m, then
/// O = sum(o_z * exp(m_z - M)) / sum(l_z * exp(m_z - M)). A split that kept
/// no key for the row (m = -inf, l = 0) contributes nothing. One thread per
/// four head-dim elements of one (row, head).
kernel void qsa_flash_split_merge(
    device const float* partialO [[buffer(0)]],
    device const float* partialML [[buffer(1)]],
    device half* O [[buffer(2)]],
    constant PrefillAttentionParams& p [[buffer(3)]],
    constant uint& splits [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint HD = kQSAFlashHD;
    const uint quad = gid % (HD / 4u);
    const uint rowHead = gid / (HD / 4u);
    const uint h = rowHead % p.numQHeads;
    const uint row = rowHead / p.numQHeads;
    if (row >= p.queryCount) return;
    const ulong stride = ulong(p.queryCount) * p.numQHeads;
    float M = -INFINITY;
    for (uint z = 0u; z < splits; ++z) {
        M = max(M, partialML[(ulong(z) * stride + rowHead) * 2u]);
    }
    float L = 0.0f;
    float4 acc = float4(0.0f);
    if (isfinite(M)) {
        for (uint z = 0u; z < splits; ++z) {
            const ulong slot = ulong(z) * stride + rowHead;
            const float mz = partialML[slot * 2u];
            if (!isfinite(mz)) continue;
            const float w = fast::exp(mz - M);
            L += partialML[slot * 2u + 1u] * w;
            acc += *reinterpret_cast<device const float4*>(partialO + slot * HD + quad * 4u) * w;
        }
    }
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    device half* out = O + ulong(row) * p.oTokenStrideElements + h * HD + quad * 4u;
    *reinterpret_cast<device half4*>(out) = half4(acc * inv);
}

[[kernel, max_total_threads_per_threadgroup(512)]]
kernel void attention_prefill_causal_tiled(
    device const half* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    // Sparse-attention selection, one row of `keepStride` bytes per query.
    // Unlike decode's single query, a chunk's rows each pick their own keys,
    // so this is a matrix and not a vector.
    device const uchar* keep [[buffer(5)]],
    constant uint& useKeep [[buffer(6)]],
    constant uint& keepStride [[buffer(7)]],
    // useKeep == 2: the selection arrived compacted as ascending key ids,
    // `keepCounts[query]` of them. The mask form made this loop O(context) --
    // one byte-load per visible key per query per head -- to discover an
    // answer the indexer already knew was O(budget). At 10k context that was
    // 4.53s per layer-chunk against 1.42s at 2.4k, where the two coincide.
    device const uint* keepIdx [[buffer(8)]],
    device const uint* keepCount [[buffer(9)]],
    constant uint& keepIdxStride [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float partial[2u * kPrefillAttentionMaxSimdGroups];

    const uint d = tid.x;
    const bool owns = d < p.headDim;
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh / q_per_kv;
    const uint abs_q = p.startPosition + t;
    uint first = 0u;
    if (p.slidingWindow != 0u && abs_q + 1u > p.slidingWindow) {
        first = abs_q + 1u - p.slidingWindow;
    }
    const uint last_exclusive = min(p.kvValidCount, abs_q + 1u);

    device const half* q_row = Q + t * p.qTokenStrideElements + qh * p.headDim;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    // Compacted selections iterate the budget; everything else iterates the
    // visible range. Both bounds are uniform across the threadgroup, so the
    // reduction below is reached by every thread the same number of times.
    const bool compacted = (useKeep == 2u);
    const uint iterations = compacted ? keepCount[t] : (last_exclusive - first);
    for (uint step = 0u; step < iterations; ++step) {
        uint key;
        if (compacted) {
            key = keepIdx[t * keepIdxStride + step];
            // The host selects only visible keys, but a stale or truncated
            // list must not read outside the cache rather than merely give a
            // wrong answer.
            if (key < first || key >= last_exclusive) { continue; }
        } else {
            key = first + step;
            // Uniform across the threadgroup -- `t` and `key` are the same for
            // every thread in it -- so skipping here cannot strand anyone at the
            // threadgroup reduction below.
            if (useKeep != 0u && keep[t * keepStride + key] == 0u) { continue; }
        }
        const uint phys_key = prefill_kv_slot(key);
        const float qv = owns ? float(q_row[d]) : 0.0f;
        const uint flat = kvh * p.headDim + d;
        const float kv = owns ? prefill_load_kv(K, phys_key, flat, p) : 0.0f;
        const uint bank = key & 1u;
        const float score = prefill_attention_tg_sum(
            qv * kv,
            lane,
            simd_group,
            simdgroups,
            partial + bank * kPrefillAttentionMaxSimdGroups) * p.scale;

        const float new_max = max(row_max, score);
        const float old_scale = row_sum > 0.0f ? fast::exp(row_max - new_max) : 0.0f;
        const float new_scale = fast::exp(score - new_max);
        if (owns) {
            const float vv = prefill_load_kv(V, phys_key, flat, p);
            acc = fma(new_scale, vv, acc * old_scale);
        }
        row_sum = row_sum * old_scale + new_scale;
        row_max = new_max;
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStrideElements + qh * p.headDim;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}

#if defined(__HAVE_TENSOR__)

constant constexpr int kPrefillTensorOpsOutputs = 8;
constant constexpr int kPrefillTensorOpsKeys = 64;
constant constexpr int kPrefillTensorOpsHeadDim = 512;

static inline void attention_prefill_full_tensorops_2d_validity_v2_impl(
    device const half* Q,
    device half* K,
    device half* V,
    device half* O,
    constant PrefillAttentionParams& p,
    uint3 tg,
    uint lid,
    uint threads,
    threadgroup half* query_tile,
    threadgroup float* score_tile,
    threadgroup float* weight_tile,
    threadgroup float* row_max,
    threadgroup float* row_sum,
    threadgroup float* row_old_scale
) {
    constexpr auto qk_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsKeys,
        kPrefillTensorOpsHeadDim,
        false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(
        kPrefillTensorOpsOutputs,
        kPrefillTensorOpsHeadDim,
        kPrefillTensorOpsKeys,
        false, false, false);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    using device_half_tensor =
        tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor =
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_float_tensor =
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

    const uint query_start = tg.x;
    const uint qh_start = tg.y * uint(kPrefillTensorOpsOutputs);
    const uint valid_query_rows =
        min(1u, p.queryCount - min(query_start, p.queryCount));
    const uint q_per_kv = p.numQHeads / p.numKVHeads;
    const uint kvh = qh_start / q_per_kv;

    for (uint linear = lid;
         linear < uint(kPrefillTensorOpsOutputs * kPrefillTensorOpsHeadDim);
         linear += threads) {
        const uint output_row =
            linear / uint(kPrefillTensorOpsHeadDim);
        const uint d = linear % uint(kPrefillTensorOpsHeadDim);
        if (valid_query_rows != 0u) {
            query_tile[linear] = Q[
                query_start * p.qTokenStrideElements
                + (qh_start + output_row) * p.headDim
                + d];
        } else {
            query_tile[linear] = half(0.0f);
        }
    }
    if (lid < uint(kPrefillTensorOpsOutputs)) {
        row_max[lid] = -INFINITY;
        row_sum[lid] = 0.0f;
        row_old_scale[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup_half_tensor query_tensor(
        query_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsHeadDim,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsHeadDim}));
    threadgroup_float_tensor weight_tensor(
        weight_tile,
        dextents<int32_t, 2>(
            kPrefillTensorOpsKeys,
            kPrefillTensorOpsOutputs),
        array<int32_t, 2>({1, kPrefillTensorOpsKeys}));
    device_half_tensor key_tensor(
        K + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(p.kvValidCount)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));
    device_half_tensor value_tensor(
        V + kvh * p.headDim,
        dextents<int32_t, 2>(
            int32_t(p.headDim),
            int32_t(p.kvValidCount)),
        array<int32_t, 2>({1, int32_t(p.kvTokenStrideElements)}));

    auto query_slice = query_tensor.slice(0, 0);
    auto first_value_slice = value_tensor.slice(0, 0);
    auto output_accumulator =
        pv_op.get_destination_cooperative_tensor<
            decltype(weight_tensor), decltype(first_value_slice), float>();
    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (output_accumulator.is_valid_element(element)) {
            output_accumulator[element] = 0.0f;
        }
    }

    // This full-attention kernel starts at key zero and ignores slidingWindow.
    // The Swift selector must dispatch it only when every prior key is visible.
    const uint last =
        min(p.kvValidCount, p.startPosition + query_start + valid_query_rows);
    for (uint key_start = 0u;
         key_start < last;
         key_start += uint(kPrefillTensorOpsKeys)) {
        auto key_slice = key_tensor.slice(0, int32_t(key_start));
        auto score_product =
            qk_op.get_destination_cooperative_tensor<
                decltype(query_slice), decltype(key_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (score_product.is_valid_element(element)) {
                score_product[element] = 0.0f;
            }
        }
        qk_op.run(query_slice, key_slice, score_product);

        #pragma clang loop unroll(full)
        for (int element = 0;
             element < score_product.get_capacity();
             ++element) {
            if (!score_product.is_valid_element(element)) continue;
            const auto position =
                score_product.get_multidimensional_index(element);
            const uint key_column = uint(position[0]);
            const uint output_row = uint(position[1]);
            score_tile[
                output_row * uint(kPrefillTensorOpsKeys) + key_column] =
                score_product[element] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < uint(kPrefillTensorOpsOutputs)) {
            const uint output_row = lid;
            const uint causal_last = valid_query_rows != 0u
                ? min(p.kvValidCount, p.startPosition + query_start + 1u)
                : 0u;
            const uint visible =
                causal_last > key_start
                    ? min(uint(kPrefillTensorOpsKeys), causal_last - key_start)
                    : 0u;

            float tile_max = -INFINITY;
            for (uint key = 0u; key < visible; ++key) {
                tile_max = max(
                    tile_max,
                    score_tile[
                        output_row * uint(kPrefillTensorOpsKeys) + key]);
            }
            const float next_max = max(row_max[output_row], tile_max);
            const float old_scale = row_sum[output_row] > 0.0f
                ? fast::exp(row_max[output_row] - next_max)
                : 0.0f;
            float tile_sum = 0.0f;
            for (uint key = 0u;
                 key < uint(kPrefillTensorOpsKeys);
                 ++key) {
                const float weight = key < visible
                    ? fast::exp(
                        score_tile[
                            output_row * uint(kPrefillTensorOpsKeys) + key]
                        - next_max)
                    : 0.0f;
                weight_tile[
                    output_row * uint(kPrefillTensorOpsKeys) + key] = weight;
                tile_sum += weight;
            }
            row_old_scale[output_row] = old_scale;
            row_sum[output_row] =
                row_sum[output_row] * old_scale + tile_sum;
            row_max[output_row] = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto value_slice = value_tensor.slice(0, int32_t(key_start));
        auto output_product =
            pv_op.get_destination_cooperative_tensor<
                decltype(weight_tensor), decltype(value_slice), float>();
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_product.get_capacity();
             ++element) {
            if (output_product.is_valid_element(element)) {
                output_product[element] = 0.0f;
            }
        }
        pv_op.run(weight_tensor, value_slice, output_product);
        #pragma clang loop unroll(full)
        for (int element = 0;
             element < output_accumulator.get_capacity();
             ++element) {
            if (!output_accumulator.is_valid_element(element)
                || !output_product.is_valid_element(element)) {
                continue;
            }
            const auto position =
                output_accumulator.get_multidimensional_index(element);
            const uint output_row = uint(position[1]);
            output_accumulator[element] =
                fma(
                    1.0f,
                    output_product[element],
                    output_accumulator[element] * row_old_scale[output_row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int element = 0;
         element < output_accumulator.get_capacity();
         ++element) {
        if (!output_accumulator.is_valid_element(element)) continue;
        const auto position =
            output_accumulator.get_multidimensional_index(element);
        const uint d = uint(position[0]);
        const uint output_row = uint(position[1]);
        if (valid_query_rows != 0u) {
            const float denominator = row_sum[output_row];
            O[
                query_start * p.oTokenStrideElements
                + (qh_start + output_row) * p.headDim
                + d] = denominator > 0.0f
                    ? half(output_accumulator[element] / denominator)
                    : half(0.0f);
        }
    }
}

kernel void attention_prefill_full_tensorops_2d_validity_v2(
    device const half* Q [[buffer(0)]],
    device half* K [[buffer(1)]],
    device half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant PrefillAttentionParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]
) {
    threadgroup half query_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsHeadDim];
    threadgroup float score_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];
    threadgroup float weight_tile[
        kPrefillTensorOpsOutputs * kPrefillTensorOpsKeys];
    threadgroup float row_max[kPrefillTensorOpsOutputs];
    threadgroup float row_sum[kPrefillTensorOpsOutputs];
    threadgroup float row_old_scale[kPrefillTensorOpsOutputs];
    attention_prefill_full_tensorops_2d_validity_v2_impl(
        Q, K, V, O, p, tg, lid, threads3.x,
        query_tile, score_tile, weight_tile,
        row_max, row_sum, row_old_scale);
}

#endif

// ---------------------------------------------------------------------------
// Per-row routed stage with each expert's weights read once per call
// (EMONE_MOE_ROWS_SHARED=1, resident short prefill / verify blocks).
//
// `moe_phase1_gate_up_act_u16load_rows` and `moe_phase2_down_reduce_k8_rows`
// run one (row, expert) pair per simdgroup, so an expert picked by several
// rows of a 16-row verify block is loaded and unpacked once per row. These
// kernels take the pairs grouped by expert (`short_branch_group_pairs` with
// edge kMoERowsSharedEdge): a simdgroup loads one weight row of one expert
// once and applies it to every row of its work item.
//
// Per row the arithmetic is the decode kernels', operation for operation: the
// same per-lane fma chains (`moe_int4_gate_up_rows_simd_dev_vec_u16load`,
// `moe_int4_gemv_row_simd_dev_vec`), the same simd_sum, the same activation,
// the same routing-weight product, and the reduce adds the residual and then
// the rank 0..7 partials in order, as `moe_phase2_down_reduce_k8_rows` does.
// Only which simdgroup does the work changes, so a row's output is the one the
// per-row kernels produce for it.
// ---------------------------------------------------------------------------

constant constexpr uint kMoERowsSharedEdge = 4;

kernel void moe_phase1_rows_shared(
    device const ShortBranchExpertAddress* experts [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs [[buffer(4)]],
    device const PrefillRoutedQMMWork* work [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& F [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint R = kMoERowsSharedEdge;
    const PrefillRoutedQMMWork item = work[tg.y];
    const uint n = min(item.rows, R);
    if (n == 0u) return;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    const uint K = moe_fc_top_k(top_k);
    const uint f = tg.x * 16u + sg_idx;
    if (f >= FF) return;

    device const uint8_t* base = experts[item.slot].blob;
    const ExpertOffsets re = routed_offsets;
    const uint n_groups = DD / kMoEGroupSize;
    const uint row_bytes = DD / 2;
    device const uint8_t* gW_row = base + re.gate_W_off + f * row_bytes;
    device const uint8_t* uW_row = base + re.up_W_off + f * row_bytes;
    device const bfloat* gS_row = (device const bfloat*)(base + re.gate_s_off) + f * n_groups;
    device const bfloat* gB_row = (device const bfloat*)(base + re.gate_b_off) + f * n_groups;
    device const bfloat* uS_row = (device const bfloat*)(base + re.up_s_off) + f * n_groups;
    device const bfloat* uB_row = (device const bfloat*)(base + re.up_b_off) + f * n_groups;

    device const half* xr[R];
    uint dst[R];
    float g_acc[R];
    float u_acc[R];
    for (uint r = 0; r < R; ++r) {
        const PrefillTokenExpertPairMSL p = sorted_pairs[item.row + min(r, n - 1u)];
        xr[r] = x + p.token * DD;
        dst[r] = (p.token * K + p.rank) * FF + f;
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* gp = (device const ushort*)(gW_row + byte_base);
        device const ushort* up = (device const ushort*)(uW_row + byte_base);
        const uint gw4 = uint(gp[0]) | (uint(gp[1]) << 16);
        const uint uw4 = uint(up[0]) | (uint(up[1]) << 16);
        const uint g = blk * 4u + (lane >> 3);
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint elem = byte_base * 2u;
        const uint gb0 = gw4 & 0xFFu;
        const uint gb1 = (gw4 >> 8) & 0xFFu;
        const uint gb2 = (gw4 >> 16) & 0xFFu;
        const uint gb3 = (gw4 >> 24) & 0xFFu;
        const float gq0 = float(gb0 & 0x0Fu), gq1 = float(gb0 >> 4);
        const float gq2 = float(gb1 & 0x0Fu), gq3 = float(gb1 >> 4);
        const float gq4 = float(gb2 & 0x0Fu), gq5 = float(gb2 >> 4);
        const float gq6 = float(gb3 & 0x0Fu), gq7 = float(gb3 >> 4);
        const uint ub0 = uw4 & 0xFFu;
        const uint ub1 = (uw4 >> 8) & 0xFFu;
        const uint ub2 = (uw4 >> 16) & 0xFFu;
        const uint ub3 = (uw4 >> 24) & 0xFFu;
        const float uq0 = float(ub0 & 0x0Fu), uq1 = float(ub0 >> 4);
        const float uq2 = float(ub1 & 0x0Fu), uq3 = float(ub1 >> 4);
        const float uq4 = float(ub2 & 0x0Fu), uq5 = float(ub2 >> 4);
        const float uq6 = float(ub3 & 0x0Fu), uq7 = float(ub3 >> 4);
        for (uint r = 0; r < R; ++r) {
            if (r >= n) break;
            const half4 xa = *((device const half4*)(xr[r] + elem));
            const half4 xb = *((device const half4*)(xr[r] + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y);
            const float e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y);
            const float e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            float g_dot = 0.0f;
            g_dot = fma(gq0, e0, g_dot); g_dot = fma(gq1, e1, g_dot);
            g_dot = fma(gq2, e2, g_dot); g_dot = fma(gq3, e3, g_dot);
            g_dot = fma(gq4, e4, g_dot); g_dot = fma(gq5, e5, g_dot);
            g_dot = fma(gq6, e6, g_dot); g_dot = fma(gq7, e7, g_dot);
            float u_dot = 0.0f;
            u_dot = fma(uq0, e0, u_dot); u_dot = fma(uq1, e1, u_dot);
            u_dot = fma(uq2, e2, u_dot); u_dot = fma(uq3, e3, u_dot);
            u_dot = fma(uq4, e4, u_dot); u_dot = fma(uq5, e5, u_dot);
            u_dot = fma(uq6, e6, u_dot); u_dot = fma(uq7, e7, u_dot);
            g_acc[r] = fma(gs, g_dot, g_acc[r]);
            g_acc[r] = fma(gb, sum, g_acc[r]);
            u_acc[r] = fma(us, u_dot, u_acc[r]);
            u_acc[r] = fma(ub, sum, u_acc[r]);
        }
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float gs = float(gS_row[g]);
        const float gb = float(gB_row[g]);
        const float us = float(uS_row[g]);
        const float ub = float(uB_row[g]);
        const uint8_t gbv = gW_row[g * (kMoEGroupSize / 2) + lane];
        const uint8_t ubv = uW_row[g * (kMoEGroupSize / 2) + lane];
        for (uint r = 0; r < R; ++r) {
            if (r >= n) break;
            const float x0 = float(xr[r][g * kMoEGroupSize + lane * 2u]);
            const float x1 = float(xr[r][g * kMoEGroupSize + lane * 2u + 1u]);
            const float sum = x0 + x1;
            float g_dot = fma(float(uint(gbv & 0x0Fu)), x0, 0.0f);
            g_dot = fma(float(uint(gbv >> 4)), x1, g_dot);
            float u_dot = fma(float(uint(ubv & 0x0Fu)), x0, 0.0f);
            u_dot = fma(float(uint(ubv >> 4)), x1, u_dot);
            g_acc[r] = fma(gs, g_dot, g_acc[r]);
            g_acc[r] = fma(gb, sum, g_acc[r]);
            u_acc[r] = fma(us, u_dot, u_acc[r]);
            u_acc[r] = fma(ub, sum, u_acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        if (r >= n) break;
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0) acts[dst[r]] = half(moe_hidden_activation(gv) * uv);
    }
}

/// Down projection of every pair of a work item against one weight row `d`
/// (one simdgroup per d), times the pair's routing weight, into `partial`
/// ([pairs, D] float, pair = token * top_k + rank). The reduce below adds them.
kernel void moe_phase2_rows_shared(
    device const ShortBranchExpertAddress* experts [[buffer(0)]],
    constant ExpertOffsets& routed_offsets [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const half* routing_w [[buffer(3)]],
    device float* partial [[buffer(4)]],
    device const PrefillTokenExpertPairMSL* sorted_pairs [[buffer(5)]],
    device const PrefillRoutedQMMWork* work [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& F [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint R = kMoERowsSharedEdge;
    const PrefillRoutedQMMWork item = work[tg.y];
    const uint n = min(item.rows, R);
    if (n == 0u) return;
    const uint DD = moe_fc_d(D);
    const uint FF = moe_fc_f(F);
    const uint K = moe_fc_top_k(top_k);
    const uint d = tg.x * 8u + sg_idx;
    if (d >= DD) return;

    device const uint8_t* base = experts[item.slot].blob;
    const ExpertOffsets re = routed_offsets;
    const uint n_groups = FF / kMoEGroupSize;
    const uint row_bytes = FF / 2;
    device const uint8_t* W_row = base + re.down_W_off + d * row_bytes;
    device const bfloat* s_row = (device const bfloat*)(base + re.down_s_off) + d * n_groups;
    device const bfloat* b_row = (device const bfloat*)(base + re.down_b_off) + d * n_groups;

    device const half* ar[R];
    uint pair_index[R];
    float acc[R];
    for (uint r = 0; r < R; ++r) {
        const PrefillTokenExpertPairMSL p = sorted_pairs[item.row + min(r, n - 1u)];
        pair_index[r] = p.token * K + p.rank;
        ar[r] = acts + pair_index[r] * FF;
        acc[r] = 0.0f;
    }

    const uint full_blocks = n_groups / 4;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint g = blk * 4u + (lane >> 3);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const uint b0 = w4 & 0xFFu;
        const uint b1 = (w4 >> 8) & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float q0 = float(b0 & 0x0Fu), q1 = float(b0 >> 4);
        const float q2 = float(b1 & 0x0Fu), q3 = float(b1 >> 4);
        const float q4 = float(b2 & 0x0Fu), q5 = float(b2 >> 4);
        const float q6 = float(b3 & 0x0Fu), q7 = float(b3 >> 4);
        for (uint r = 0; r < R; ++r) {
            if (r >= n) break;
            const half4 xa = *((device const half4*)(ar[r] + elem));
            const half4 xb = *((device const half4*)(ar[r] + elem + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y);
            const float e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y);
            const float e6 = float(xb.z), e7 = float(xb.w);
            float dot = 0.0f;
            dot = fma(q0, e0, dot); dot = fma(q1, e1, dot);
            dot = fma(q2, e2, dot); dot = fma(q3, e3, dot);
            dot = fma(q4, e4, dot); dot = fma(q5, e5, dot);
            dot = fma(q6, e6, dot); dot = fma(q7, e7, dot);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            acc[r] = fma(s, dot, acc[r]);
            acc[r] = fma(b, sum, acc[r]);
        }
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (kMoEGroupSize / 2) + lane];
        for (uint r = 0; r < R; ++r) {
            if (r >= n) break;
            const float x0 = float(ar[r][g * kMoEGroupSize + lane * 2u]);
            const float x1 = float(ar[r][g * kMoEGroupSize + lane * 2u + 1u]);
            float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
            dot = fma(float(uint(byte >> 4)), x1, dot);
            acc[r] = fma(s, dot, acc[r]);
            acc[r] = fma(b, x0 + x1, acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        if (r >= n) break;
        const float value = simd_sum(acc[r]);
        if (lane == 0) {
            partial[pair_index[r] * DD + d] = float(routing_w[pair_index[r]]) * value;
        }
    }
}

/// y[row, d] = residual[row, d] + the row's eight weighted partials, added in
/// rank order from a float accumulator, as `moe_phase2_down_reduce_k8_rows`.
kernel void moe_rows_shared_reduce_k8(
    device const float* partial [[buffer(0)]],
    device const half* residual [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint DD = moe_fc_d(D);
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= DD || row >= rows) return;
    device const float* p = partial + (row * 8u) * DD + d;
    float acc = float(residual[row * DD + d]);
    acc += p[0]; acc += p[DD]; acc += p[2u * DD]; acc += p[3u * DD];
    acc += p[4u * DD]; acc += p[5u * DD]; acc += p[6u * DD]; acc += p[7u * DD];
    y[row * DD + d] = half(acc);
}
