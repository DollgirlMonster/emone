import Testing

@testable import Emone

/// Pins the Qwen4-35B-A3B preset against the official checkpoint's config.json
/// (Qwen/Qwen4-35B-A3B, 2026-12-03), and the rule that picks it: one family,
/// two geometries, told apart by hidden size and depth.
@Suite struct Qwen4ArchTests {
    @Test func geometryMatchesTheOfficialConfig() {
        let arch = ArchConfig.qwen4_35B_A3B
        #expect(arch.family == .qwen38flash)
        #expect(arch.hiddenSize == 2048)
        #expect(arch.numLayers == 40)
        #expect(arch.numExperts == 256)
        #expect(arch.topKExperts == 8)
        #expect(arch.moeIntermediateSize == 512)
        #expect(arch.intermediateSize == 512)
        #expect(arch.numHeads == 16 && arch.numFullKVHeads == 2)
        #expect(arch.fullHeadDim == 256)
        #expect(arch.vocabSize == 248_320)
        #expect(arch.routerNormTopK)
        #expect(arch.quantGroupSize == 64)
        let fullLayers = arch.fullAttentionLayerMask.enumerated()
            .filter { $0.element == 1 }.map(\.offset)
        #expect(fullLayers == Array(stride(from: 3, to: 40, by: 4)))
        // GDN 16 QK / 32 V heads, dim 128, sigmoid output gate.
        #expect(arch.linearAttention.qkvDim == 8_192)
        #expect(arch.linearAttention.valueDim == 4_096)
        #expect(arch.linearAttention.outputGate == .sigmoid)
        #expect(arch.hyperConnections.count == 4)
        #expect(arch.hyperConnections.lowRank == 256)
        #expect(arch.sparseIndexer.numHeads == 4 && arch.sparseIndexer.headDim == 128)
        #expect(arch.sparseIndexer.budget == 2048 && arch.sparseIndexer.compressRatio == 4)
        // PLE: 16 lookups per token into 128-wide rows, at layer index 1.
        #expect(arch.ple.layerIndices == [1])
        #expect(arch.ple.ngramHeads == 16)
        #expect(arch.ple.headDim == 128)
        #expect(arch.ple.vocabSizeBase == 10_000_000)
        #expect(arch.ple.vocabDivisor == 512)
        #expect(arch.ple.seed == 1234)
    }

    /// Qwen 4 is trained to 1M at its own RoPE frequencies; every earlier
    /// model, the 125B included, stops at 262K and needs YaRN past it.
    @Test func onlyQwen4IsNativeToOneMillion() {
        #expect(ArchConfig.qwen4_35B_A3B.nativeContextTokens == 1_048_576)
        #expect(ArchConfig.qwen38FlashNext.nativeContextTokens == 262_144)
        #expect(ArchConfig.qwen36_35B_A3B.nativeContextTokens == 262_144)
        #expect(
            ArchConfig.knownArchitectures.values.allSatisfy {
                $0.nativeContextTokens == RuntimeConfiguration.nativeMaximumContextTokens
            })
    }

    @Test func theFamilysTwoGeometriesAreDistinguishable() {
        let keys = ArchConfig.qwen4ExpVariants.map { "\($0.hiddenSize)x\($0.numLayers)" }
        #expect(keys == ["2560x48", "2048x40"])
        #expect(Set(keys).count == keys.count)
        #expect(ArchConfig.qwen4ExpVariants.allSatisfy { $0.family == .qwen38flash })
        // The registry keeps naming the 125B, so code that reads it for the
        // family alone sees the model it always did.
        #expect(ArchConfig.knownArchitectures[.qwen38flash] == .qwen38FlashNext)
    }
}
