import Foundation
import Testing

@testable import EmoneRepackCore

/// `ArchInfo` parsing for Qwen4-35B-A3B (`model_type: qwen4_moe`), against the
/// values of the official checkpoint's config.json (Qwen/Qwen4-35B-A3B,
/// published 2026-12-03). `qwen4_moe` is `qwen4_exp` under another name, so it
/// parses into the same family at its own geometry.
@Suite("Qwen4Moe ArchInfo")
struct Qwen4MoeArchInfoTests {
    private static func configJSON(
        modelType: String = "qwen4_moe",
        overrides: [String: Any] = [:]
    ) throws -> Data {
        var layerTypes: [String] = []
        for i in 0..<40 {
            layerTypes.append((i + 1) % 4 == 0 ? "full_attention" : "linear_attention")
        }
        var text: [String: Any] = [
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "vocab_size": 248_320,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4, "hc_lowrank": 256,
            "indexer_n_heads": 4, "indexer_kv_heads": 1,
            "indexer_head_dim": 128, "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2], "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4, "ngram_size": 3,
            "ngram_vocab_size_base": 10_000_000, "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 512,
            "hidden_act": "silu", "output_gate_type": "sigmoid",
            "tie_word_embeddings": false, "layer_types": layerTypes,
            "rope_parameters": [
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
            ],
        ]
        for (k, v) in overrides { text[k] = v }
        let root: [String: Any] = [
            "model_type": modelType,
            "text_config": text,
            "quantization": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        return try JSONSerialization.data(withJSONObject: root)
    }

    private static func load(_ data: Data) throws -> ArchInfo {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4moe-\(UUID().uuidString).json")
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try ArchInfo.load(configPath: url.path)
    }

    @Test("Parses Qwen4-35B-A3B into the qwen4_exp family at its own geometry")
    func parsesGeometry() throws {
        let a = try Self.load(Self.configJSON())
        #expect(a.family == .qwen38flash)
        #expect(a.hiddenSize == 2048)
        #expect(a.numLayers == 40)
        #expect(a.numExperts == 256)
        #expect(a.topKExperts == 8)
        #expect(a.moeIntermediateSize == 512)
        #expect(a.intermediateSize == 512)
        #expect(a.numHeads == 16)
        #expect(a.linearNumVHeads == 32)
        #expect(a.hcLowRank == 256)
        #expect(a.indexerBudget == 2048)
        #expect(a.pleLayerIndices == [1])
        #expect(a.pleEmbedDim == 2048)
        #expect(a.pleVocabSizeBase == 10_000_000)
        #expect(a.pleVocabDivisor == 512)
        #expect(a.fullAttentionLayerMask.filter { $0 == 1 }.count == 10)
        #expect(a.attnOutputGate)
    }

    @Test("qwen4_exp at the 35B shape is held to the same contract")
    func sameUnderEitherName() throws {
        let a = try Self.load(Self.configJSON(modelType: "qwen4_exp"))
        #expect(a.hiddenSize == 2048 && a.topKExperts == 8)
    }

    @Test("A config at the 35B shape that disagrees with the contract is refused")
    func contractRejectsMismatch() {
        #expect(throws: (any Error).self) {
            _ = try Self.load(Self.configJSON(overrides: ["hc_lowrank": 320]))
        }
        #expect(throws: (any Error).self) {
            _ = try Self.load(Self.configJSON(overrides: ["num_experts_per_tok": 10]))
        }
    }
}
