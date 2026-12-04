#include <metal_stdlib>
using namespace metal;

// ============================================================================
// inkling2_attention — one query token of Inkling 2 attention, for decode:
// grouped-query attention with no RoPE, a learned relative-position bias, a
// per-head sink logit, an optional sliding window, and an optional sigmoid
// output gate.
//
// Compiled as its own library (module "inkling2_attention"), apart from the
// shared runtime library and the other Inkling 2 kernels, so a defect here
// stops only this kernel.
//
// Definition in `benchmark/inkling2_layer_ref.py` (`attention_step`, `gate`),
// transcribed from llama.cpp's graph for the model and checked against its
// formulation in `test_inkling2_layer_ref.py`; tested against
// `Inkling2LayerRef.attentionStep` and the `attention.json` fixtures. First
// cut, for correctness; not tuned.
//
// For query head h (KV head g = h / (H / Hkv)) and the key at row j, position
// first_pos + j, distance t = pos - first_pos - j:
//   masked             if t < 0, or t >= window when window != 0
//   score_j = q.k_j / sqrt(128) + (t < extent ? r . rel_table[t] : 0)
//   out     = sum_j exp(score_j) v_j / (exp(sink) + sum_j exp(score_j))
//   out    *= sigmoid(gate_pre)   when has_gate
// The sink is one more softmax logit whose value is zero.
//
// Grid: one threadgroup of 256 threads (8 simdgroups) per query head. Each
// simdgroup takes every 8th visible key with its own running softmax; lane l
// holds dims 4l..4l+3 of the head (head_dim is fixed at 128) and, for l <
// d_rel, one dim of the relative query. The eight partial softmaxes and the
// sink are combined at the end in threadgroup memory.
// ============================================================================

constant constexpr uint kHeadDim = 128;
constant constexpr uint kSimdgroups = 8;

struct Inkling2AttentionParams {
    uint keys;       // T, rows in `keys` and `values`
    uint first_pos;  // position of row 0
    uint pos;        // position of the query
    uint window;     // 0: none
    uint extent;     // rows in `rel_table`
    uint heads;      // H
    uint kv_heads;   // Hkv, divides H
    uint d_rel;      // at most 32
    uint has_gate;
};

[[kernel]] void inkling2_attention_decode(
    device const half*  q         [[buffer(0)]],  // [H, 128]
    device const half*  keys      [[buffer(1)]],  // [T, Hkv, 128]
    device const half*  values    [[buffer(2)]],  // [T, Hkv, 128]
    device const half*  r         [[buffer(3)]],  // [H, d_rel]
    device const float* rel_table [[buffer(4)]],  // [extent, d_rel]
    device const half*  sinks     [[buffer(5)]],  // [H]
    device const half*  gate_pre  [[buffer(6)]],  // [H, 128], read when has_gate
    device half*        out       [[buffer(7)]],  // [H, 128]
    constant Inkling2AttentionParams& p [[buffer(8)]],
    uint h    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_m[kSimdgroups];
    threadgroup float tg_l[kSimdgroups];
    threadgroup float tg_acc[kSimdgroups][kHeadDim];

    const uint g = h / (p.heads / p.kv_heads);
    const float4 q4 = float4(*(device const half4*)(q + ulong(h) * kHeadDim + lane * 4u));
    const float rl = lane < p.d_rel ? float(r[ulong(h) * p.d_rel + lane]) : 0.0f;
    const float inv_sqrt_d = rsqrt(float(kHeadDim));

    // Visible rows: t = pos - first_pos - j in [0, window), so
    // j in [newest - window + 1, newest] with newest = pos - first_pos.
    const int newest = min(int(p.keys) - 1, int(p.pos) - int(p.first_pos));
    const int oldest = p.window != 0u ? max(0, int(p.pos) - int(p.first_pos) - int(p.window) + 1) : 0;

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    const ulong row = ulong(p.kv_heads) * kHeadDim;
    for (int j = oldest + int(sg); j <= newest; j += int(kSimdgroups)) {
        const ulong at = ulong(j) * row + ulong(g) * kHeadDim + lane * 4u;
        const float4 k4 = float4(*(device const half4*)(keys + at));
        float part = dot(q4, k4) * inv_sqrt_d;
        const uint t = uint(int(p.pos) - int(p.first_pos) - j);
        if (t < p.extent && lane < p.d_rel) part = fma(rl, rel_table[ulong(t) * p.d_rel + lane], part);
        const float s = simd_sum(part);
        const float m_new = max(m, s);
        const float scale = exp(m - m_new);
        const float e = exp(s - m_new);
        acc = acc * scale + e * float4(*(device const half4*)(values + at));
        l = l * scale + e;
        m = m_new;
    }
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
    for (uint i = 0; i < 4u; ++i) tg_acc[sg][lane * 4u + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid >= kHeadDim) return;
    // The sink is finite, so `top` is too, and an empty simdgroup's
    // exp(-inf - top) is exactly 0.
    const float sink = float(sinks[h]);
    float top = sink;
    for (uint i = 0; i < kSimdgroups; ++i) top = max(top, tg_m[i]);
    float sum = exp(sink - top);
    float v = 0.0f;
    for (uint i = 0; i < kSimdgroups; ++i) {
        const float w = exp(tg_m[i] - top);
        sum = fma(tg_l[i], w, sum);
        v = fma(tg_acc[i][tid], w, v);
    }
    v /= sum;
    if (p.has_gate != 0u) v /= 1.0f + exp(-float(gate_pre[ulong(h) * kHeadDim + tid]));
    out[ulong(h) * kHeadDim + tid] = half(v);
}
