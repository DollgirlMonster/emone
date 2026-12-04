import Foundation

/// Inkling 2 Mini's `config.json`, read and checked: what emone (and
/// llama.cpp) implement, and nothing it would have to guess at. Mirrors
/// `benchmark/inkling2_model.py`, `Config`.
///
/// Not wired into model loading yet: the converter and loader come next.
struct Inkling2Config: Equatable, Sendable {
    var hidden: Int
    var layers: Int
    var vocab: Int
    var vocabUnpadded: Int
    var heads: Int
    var kvHeads: Int
    var headDim: Int
    var dRel: Int
    var relExtent: Int
    var window: Int
    var localLayers: Set<Int>
    var convKernel: Int
    var blockSize: Int
    var experts: Int
    var topK: Int
    var expertWidth: Int
    var routeScale: Double
    var situBeta: Double
    var situLinearBeta: Double
    var qkClip: Double
    var relClip: Double
    var logScaleFloor: Int
    var logScaleAlpha: Double
    var rmsEps: Double
    var finalSoftcap: Double
    var loopStart: Int
    var loopEnd: Int
    var passes: Int
    var gateRank: Int
    var eos: Int

    struct Invalid: Error, CustomStringConvertible, Equatable {
        var reason: String
        var description: String { "invalid or unsupported Inkling 2 config: \(reason)" }
    }

    private struct File: Decodable {
        struct Loop: Decodable {
            var core_start: Int
            var core_end: Int
            var num_passes: Int
            var gate_rank: Int
            var is_varloop: Bool?
        }
        struct Text: Decodable {
            var hidden_size: Int
            var num_hidden_layers: Int
            var vocab_size: Int
            var unpadded_vocab_size: Int
            var num_attention_heads: Int
            var num_key_value_heads: Int
            var head_dim: Int
            var d_rel: Int
            var rel_extent: Int
            var sliding_window_size: Int
            var local_layer_ids: [Int]
            var sconv_kernel_size: Int
            var n_layers_per_attn_res_block: Int
            var n_routed_experts: Int
            var num_experts_per_tok: Int
            var intermediate_size: Int
            var route_scale: Double
            var mlp_gate_softcap: Double
            var mlp_up_softcap: Double
            var qk_l2_clip_threshold: Double
            var rel_l2_clip_threshold: Double
            var log_scaling_n_floor: Int
            var log_scaling_alpha: Double
            var rms_norm_eps: Double
            var final_logit_softcapping: Double
            var loop_config: Loop
            var q_bias: Bool?
            var o_bias: Bool?
            var n_shared_experts: Int?
            var use_value_norm_no_gamma: Bool?
            var attn_res_normalize_values: Bool?
            var use_gate_bias: Bool?
            var swa_head_dim: Int?
            var swa_num_attention_heads: Int?
            var swa_num_key_value_heads: Int?
        }
        var model_type: String
        var eos_token_id: Int
        var text_config: Text
    }

    static func load(_ url: URL) throws -> Inkling2Config {
        try decode(Data(contentsOf: url))
    }

    static func decode(_ data: Data) throws -> Inkling2Config {
        let file = try JSONDecoder().decode(File.self, from: data)
        guard file.model_type == "inkling2_loop" else {
            throw Invalid(reason: "model_type \(file.model_type)")
        }
        let t = file.text_config
        let unsupported: [(String, Bool)] = [
            ("q_bias", t.q_bias ?? false),
            ("o_bias", t.o_bias ?? false),
            ("n_shared_experts", (t.n_shared_experts ?? 0) != 0),
            ("use_value_norm_no_gamma", !(t.use_value_norm_no_gamma ?? true)),
            ("attn_res_normalize_values", !(t.attn_res_normalize_values ?? true)),
            ("use_gate_bias", !(t.use_gate_bias ?? true)),
            ("is_varloop", t.loop_config.is_varloop ?? false),
            ("swa_head_dim", (t.swa_head_dim ?? t.head_dim) != t.head_dim),
            ("swa_num_attention_heads", (t.swa_num_attention_heads ?? t.num_attention_heads) != t.num_attention_heads),
            ("swa_num_key_value_heads", (t.swa_num_key_value_heads ?? t.num_key_value_heads) != t.num_key_value_heads),
        ]
        if let bad = unsupported.first(where: { $0.1 }) {
            throw Invalid(reason: "unsupported \(bad.0)")
        }
        let c = Inkling2Config(
            hidden: t.hidden_size, layers: t.num_hidden_layers, vocab: t.vocab_size,
            vocabUnpadded: t.unpadded_vocab_size, heads: t.num_attention_heads,
            kvHeads: t.num_key_value_heads, headDim: t.head_dim, dRel: t.d_rel,
            relExtent: t.rel_extent, window: t.sliding_window_size,
            localLayers: Set(t.local_layer_ids), convKernel: t.sconv_kernel_size,
            blockSize: t.n_layers_per_attn_res_block, experts: t.n_routed_experts,
            topK: t.num_experts_per_tok, expertWidth: t.intermediate_size,
            routeScale: t.route_scale, situBeta: t.mlp_gate_softcap,
            situLinearBeta: t.mlp_up_softcap, qkClip: t.qk_l2_clip_threshold,
            relClip: t.rel_l2_clip_threshold, logScaleFloor: t.log_scaling_n_floor,
            logScaleAlpha: t.log_scaling_alpha, rmsEps: t.rms_norm_eps,
            finalSoftcap: t.final_logit_softcapping,
            loopStart: t.loop_config.core_start, loopEnd: t.loop_config.core_end,
            passes: t.loop_config.num_passes, gateRank: t.loop_config.gate_rank,
            eos: file.eos_token_id)
        try c.validate()
        return c
    }

    func validate() throws {
        func need(_ ok: Bool, _ what: String) throws {
            if !ok { throw Invalid(reason: what) }
        }
        try need(min(hidden, layers, heads, kvHeads, headDim) > 0, "sizes")
        try need(heads % kvHeads == 0, "heads must be a multiple of kv heads")
        try need(vocabUnpadded > 0 && vocabUnpadded <= vocab, "vocabulary")
        try need(min(dRel, relExtent, window, blockSize, logScaleFloor) > 0, "attention sizes")
        try need((2...64).contains(convKernel), "conv kernel")
        try need(topK > 0 && topK <= experts, "experts")
        try need(localLayers.allSatisfy { (0..<layers).contains($0) }, "local_layer_ids")
        for v in [rmsEps, qkClip, relClip, situBeta, situLinearBeta, routeScale] {
            try need(v.isFinite && v > 0, "norm, clip and scale parameters must be finite and positive")
        }
        try need(logScaleAlpha.isFinite && logScaleAlpha >= 0, "log scale alpha")
        try need(loopStart > 0 && loopStart < loopEnd && loopEnd <= layers, "loop core")
        try need(loopStart % blockSize == 0 && loopEnd % blockSize == 0, "loop core must start and end on block boundaries")
        try need(passes >= 2 && gateRank >= 1, "loop passes and rank")
    }

    func isLocal(_ layer: Int) -> Bool { localLayers.contains(layer) }
    var core: Int { loopEnd - loopStart }
    /// Layer visits per token, which is also the number of KV and conv-state slots.
    var visits: Int { layers + (passes - 1) * core }
    var kvDim: Int { kvHeads * headDim }

    /// Channel offsets of the four convolutions in one slot's conv state, in
    /// llama.cpp's order, and the total.
    struct ConvOffsets: Equatable {
        var k: Int
        var v: Int
        var attn: Int
        var ffn: Int
        var total: Int
    }

    var convOffsets: ConvOffsets {
        ConvOffsets(k: 0, v: kvDim, attn: 2 * kvDim, ffn: 2 * kvDim + hidden, total: 2 * kvDim + 2 * hidden)
    }

    /// llama.cpp `layer_phys`: slots past the physical layers repeat the core.
    func layer(ofSlot slot: Int) -> Int {
        slot < layers ? slot : loopStart + (slot - layers) % core
    }
}
