import Darwin
import Foundation
import Testing

@testable import Emone

/// One profile per (model, width), resolved family -> table -> environment.
@Suite struct ModelProfileTests {
    static let shipped: [(String, ModelFamily)] = [
        ("qwen3.6-35b-a3b", .qwen36), ("ornith-1.5-35b-a3b", .qwen36),
        ("qwen-agentworld", .qwen36), ("kat-coder-v2.5", .qwen36),
        ("qwen3.8-flash-next", .qwen38flash), ("qwen3.8-27b", .qwen35Dense),
    ]

    @Test func everyShippedInstallHasItsOwnRow() {
        for (id, family) in Self.shipped {
            for bits in [4, 8] {
                let p = ModelProfile.resolve(
                    modelID: id, family: family, weightBits: bits, environment: [:])
                #expect(p.isTabled, "\(id) \(bits)-bit falls back to its family")
                #expect(p.key == ModelProfile.Key(id, bits))
            }
        }
        #expect(ModelProfile.table.count == 15)
    }

    /// The decision models (Kev, Rev) ship at 8 bits only, so they are checked
    /// apart from the 4/8 pairs.
    @Test(arguments: ["kev-0.8b", "rev-0.8b"])
    func theDecisionModelsTakeTheDensePrefillSwitches(id: String) {
        let model = ModelProfile.resolve(
            modelID: id, family: .qwen35Dense, weightBits: 8, environment: [:])
        #expect(model.isTabled)
        #expect(model.prefillGDNChunked && model.prefillDenseQMM && model.prefillDenseFlash)
        #expect(model.prefillSmallChunkQMM)
        #expect(model.prefillChunkTokens == 4_096)
        #expect(
            !ModelProfile.resolve(
                modelID: id, family: .qwen35Dense, weightBits: 4, environment: [:]
            ).isTabled)
    }

    /// The flash key split ships on the two 35B 4-bit rows the divergence
    /// overview measured (Emone-8d0) and nowhere else in that family;
    /// either environment value overrides the row.
    @Test(arguments: [("qwen3.6-35b-a3b", ModelFamily.qwen36), ("ornith-1.5-35b-a3b", .qwen36)])
    func theMeasured35BRowsTakeTheFlashKeySplit(id: String, family: ModelFamily) {
        #expect(
            ModelProfile.resolve(modelID: id, family: family, weightBits: 4, environment: [:])
                .prefillFlashKeySplit)
        #expect(
            !ModelProfile.resolve(modelID: id, family: family, weightBits: 8, environment: [:])
                .prefillFlashKeySplit)
        #expect(
            !ModelProfile.resolve(
                modelID: id, family: family, weightBits: 4,
                environment: ["EMONE_PREFILL_FLASH_SPLIT": "0"]
            ).prefillFlashKeySplit)
        #expect(
            ModelProfile.resolve(
                modelID: id, family: family, weightBits: 8,
                environment: ["EMONE_PREFILL_FLASH_SPLIT": "1"]
            ).prefillFlashKeySplit)
    }

    /// Decode attention on the simdgroup pass 1 ships on Qwen 3.6 4-bit only
    /// (the measured row); either environment value overrides it.
    @Test func onlyTheQwen36FourBitRowDecodesOnTheSimdPass() {
        func simd(_ id: String, _ bits: Int, _ env: [String: String] = [:]) -> Bool {
            ModelProfile.resolve(
                modelID: id, family: .qwen36, weightBits: bits, environment: env
            ).decodeSimd
        }
        #expect(simd("qwen3.6-35b-a3b", 4))
        #expect(!simd("qwen3.6-35b-a3b", 8))
        #expect(!simd("ornith-1.5-35b-a3b", 4))
        #expect(!simd("qwen3.6-35b-a3b", 4, ["EMONE_ATTN_DECODE_SIMD": "0"]))
        #expect(simd("qwen3.6-35b-a3b", 8, ["EMONE_ATTN_DECODE_SIMD": "1"]))
    }

    /// Small-chunk QMM ships on the same two rows, on the same evidence.
    @Test(arguments: [("qwen3.6-35b-a3b", ModelFamily.qwen36), ("ornith-1.5-35b-a3b", .qwen36)])
    func theMeasured35BRowsTakeSmallChunkQMM(id: String, family: ModelFamily) {
        #expect(
            ModelProfile.resolve(modelID: id, family: family, weightBits: 4, environment: [:])
                .prefillSmallChunkQMM)
        #expect(
            !ModelProfile.resolve(modelID: id, family: family, weightBits: 8, environment: [:])
                .prefillSmallChunkQMM)
        #expect(
            !ModelProfile.resolve(
                modelID: id, family: family, weightBits: 4,
                environment: ["EMONE_PREFILL_SMALL_QMM": "0"]
            ).prefillSmallChunkQMM)
    }

    @Test func modelsSharingAFamilyResolveIndependently() {
        // Same family, different keys: editing one row cannot move the other.
        let a = ModelProfile.resolve(
            modelID: "qwen-agentworld", family: .qwen36, weightBits: 4, environment: [:])
        let q = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: [:])
        #expect(a.key != q.key)
        #expect(ModelProfile.table[a.key] != nil && ModelProfile.table[q.key] != nil)
    }

    @Test func tabledValuesMatchWhatWasMeasured() {
        let q38 = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4, environment: [:])
        #expect(q38.expertCacheBudgetBytes == 16 << 30)
        // 16 GiB lands on exactly 128 slots for this payload (2,768,896-byte
        // stride, 48 layers), and only where a third of RAM affords it.
        #expect(
            RuntimeConfiguration.expertCacheSlots(
                expertStrideBytes: 2_768_896, layers: 48,
                budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
                    q38.expertCacheBudgetBytes, physicalMemory: 64 << 30)) == 128)
        #expect(
            RuntimeConfiguration.affordableExpertCacheBudget(
                q38.expertCacheBudgetBytes, physicalMemory: 24 << 30) == 8 << 30)
        // Depth 1 since 2026-09-21: the ring was re-measured and wins at both
        // prompt lengths now (7-token +15.7%, ~500-token +14.6%), which
        // supersedes the 2026-09-05 decision to leave it off.
        #expect(q38.prefetchDepth == 1)
        #expect(q38.keepExpertCacheWired)
        let q38b = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 8, environment: [:])
        #expect(q38b.expertCacheBudgetBytes == Int(9.5 * Double(1 << 30)))
        // Inferred from the 4-bit A/B (see the 8-bit row comment), not measured.
        #expect(q38b.prefetchDepth == 1)
        #expect(q38.sampling.temperature == 1.0 && q38.sampling.topP == 0.95)
        #expect(!q38.hcFused && !q38.qsaGPUSelect)
        // Prefill, spike 10 and its surprisal A/B (docs/m1-prefill-spike.md).
        #expect(q38.prefillChunkTokens == 32_768)
        #expect(q38.prefillWideMPP && q38.prefillRoutedMPP)
        // The chunked GDN recurrence, 2026-10-03 and its surprisal A/B.
        #expect(q38.prefillGDNChunked)
        // QSA attention as masked flash tiles, 2026-10-03 and its surprisal A/B.
        #expect(q38.prefillQSAFlash)
        // Routed experts as tiled QMMs, 2026-10-03 and its surprisal A/B.
        #expect(q38.prefillRoutedQMM && q38.prefillDenseQMM)
        // Not carried to 8-bit: no surprisal check has seen those weights.
        #expect(q38b.prefillChunkTokens == 4_096)
        #expect(!q38b.prefillWideMPP && !q38b.prefillRoutedMPP)
        #expect(!q38b.prefillGDNChunked)
        #expect(!q38b.prefillQSAFlash && !q38b.prefillRoutedQMM && !q38b.prefillDenseQMM)
        let q36 = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 8, environment: [:])
        #expect(q36.expertCacheBudgetBytes == 12 << 30)
        #expect(q36.keepExpertCacheWired)
        let q36four = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: [:])
        #expect(q36four.expertCacheBudgetBytes == 17 << 30)
        #expect(q36four.prefillChunkTokens == 16_384)
        // 64 GB holds the whole expert set: all 256 slots.
        #expect(
            RuntimeConfiguration.expertCacheSlots(
                expertStrideBytes: 1_769_472, layers: 40,
                budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
                    q36four.expertCacheBudgetBytes, physicalMemory: 64 << 30)) == 256)
        #expect(q36.prefetchDepth == 1)
        #expect(q36.prefillChunkTokens == 4_096)
        #expect(q36.sampling == GenerationDefaults.house)
        #expect(!q36.prefillWideMPP && !q36.prefillRoutedMPP)
        #expect(!q36.prefillGDNChunked)
        #expect(!q36.prefillQSAFlash)
    }

    /// The prefill switches ship where they were measured: all of them on
    /// the Qwen3.8-architecture 4-bit rows (the 125B and Qwen4-35B-A3B), the
    /// non-QSA ones on the Qwen 3.6 and Ornith 1.5 4-bit rows, the non-routed
    /// ones on the dense rows; every other row, and every family fallback,
    /// keeps the default kernels.
    @Test func prefillSwitchesShipOnlyWhereMeasured() {
        let q38: Set<ModelProfile.Key> = [
            ModelProfile.Key("qwen3.8-flash-next", 4), ModelProfile.Key("qwen4-35b-a3b", 4),
        ]
        let hybrids: Set<ModelProfile.Key> = [
            ModelProfile.Key("qwen3.6-35b-a3b", 4), ModelProfile.Key("ornith-1.5-35b-a3b", 4),
        ]
        // Dense: no routed experts, so no routed switches. Kev-0.8B and
        // Rev-0.8B were measured against their own fp32 references
        // (benchmark/kev/, benchmark/rev/).
        let dense: Set<ModelProfile.Key> = [
            ModelProfile.Key("qwen3.8-27b", 4), ModelProfile.Key("kev-0.8b", 8),
            ModelProfile.Key("rev-0.8b", 8),
        ]
        for (key, row) in ModelProfile.table {
            let isQ38 = q38.contains(key)
            let routed = isQ38 || hybrids.contains(key)
            let measured = routed || dense.contains(key)
            let name = Comment(rawValue: "\(key.modelID) \(key.weightBits)")
            #expect(row.wideMPP == isQ38, name)
            #expect(row.qsaFlash == isQ38, name)
            #expect(row.qsaPacked == isQ38, name)
            #expect(row.routerLogits == routed, name)
            #expect(row.routedMPP == routed, name)
            #expect(row.routedQMM == routed, name)
            #expect(row.gdnChunked == measured, name)
            #expect(row.denseQMM == measured, name)
            #expect(row.denseFlash == measured, name)
            #expect(row.decodeLong == hybrids.contains(key), name)
        }
        let fallback = ModelProfile.resolve(
            modelID: "unknown", family: .qwen36, weightBits: 4, environment: [:])
        #expect(!fallback.prefillWideMPP && !fallback.prefillRoutedMPP)
        #expect(!fallback.prefillGDNChunked)
        #expect(!fallback.prefillQSAFlash && !fallback.prefillRoutedQMM)
        #expect(!fallback.prefillDenseQMM && !fallback.prefillDenseFlash)
        #expect(!fallback.prefillQSAPacked)
        #expect(!fallback.prefillRouterLogits)
        #expect(!fallback.decodeLong)
        let longOff = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4,
            environment: ["EMONE_ATTN_DECODE_LONG": "0"])
        #expect(!longOff.decodeLong)
        let forcedOff = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4,
            environment: ["EMONE_PREFILL_ROUTER_LOGITS": "0"])
        #expect(!forcedOff.prefillRouterLogits)
    }

    @Test func samplingRowsFollowTheirSeries() {
        let qwen36Series = GenerationDefaults.Sampling(
            temperature: 0.6, topK: GenerationDefaults.topK, topP: 0.95)
        let qwen38Series = GenerationDefaults.Sampling(
            temperature: 1.0, topK: GenerationDefaults.topK, topP: 0.95)
        let expected: [(String, ModelFamily, GenerationDefaults.Sampling)] = [
            ("qwen3.6-35b-a3b", .qwen36, qwen36Series),
            ("qwen-agentworld", .qwen36, qwen36Series),
            // A fine-tune does not inherit its base's sampling: KAT-Coder's own
            // generation_config.json asks for 1.0, so its rows must not be
            // swept along by the 0.6 the rest of the qwen36 series uses.
            ("kat-coder-v2.5", .qwen36, qwen38Series),
            ("qwen3.8-flash-next", .qwen38flash, qwen38Series),
            // Its card's thinking row, the same as Flash-Next's; the dense family
            // would otherwise hand it Qwen 3.5's 0.6.
            ("qwen3.8-27b", .qwen35Dense, qwen38Series),
            // Not a Qwen-named series: it keeps the house values until its own
            // card is checked.
            ("ornith-1.5-35b-a3b", .qwen36, GenerationDefaults.house),
        ]
        for (id, family, sampling) in expected {
            for bits in [4, 8] {
                let p = ModelProfile.resolve(
                    modelID: id, family: family, weightBits: bits, environment: [:])
                #expect(p.sampling == sampling, "\(id) \(bits)-bit")
            }
        }
    }

    /// The ids the installer writes (`SupportedModelSource`, which this test
    /// target cannot import) carry the width; they must still find their row.
    @Test func installerIDsWithAWidthSuffixFindTheirRow() {
        let installed: [(String, ModelFamily, Int, String)] = [
            ("qwen3.6-35b-a3b-4bit", .qwen36, 4, "qwen3.6-35b-a3b"),
            ("qwen3.6-35b-a3b-8bit", .qwen36, 8, "qwen3.6-35b-a3b"),
            ("ornith-1.5-35b-a3b-4bit", .qwen36, 4, "ornith-1.5-35b-a3b"),
            ("ornith-1.5-35b-a3b-8bit", .qwen36, 8, "ornith-1.5-35b-a3b"),
            ("qwen3.8-flash-next-4bit", .qwen38flash, 4, "qwen3.8-flash-next"),
        ]
        for (id, family, bits, row) in installed {
            let p = ModelProfile.resolve(
                modelID: id, family: family, weightBits: bits, environment: [:])
            #expect(p.isTabled, "\(id) falls back to its family")
            #expect(p.key == ModelProfile.Key(row, bits))
        }
        let q38 = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next-4bit", family: .qwen38flash, weightBits: 4,
            environment: [:])
        #expect(q38.keepExpertCacheWired)
        // Only a trailing width is stripped.
        #expect(ModelProfile.tableModelID("qwen3.6-35b-a3b-mtp-4bit") == "qwen3.6-35b-a3b-mtp")
        #expect(ModelProfile.tableModelID("some-4bit-model") == "some-4bit-model")
    }

    @Test func unknownModelFallsBackToItsFamily() {
        let p = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b-mtp-4bit", family: .qwen36MTP, weightBits: 4, environment: [:]
        )
        #expect(!p.isTabled)
        let f = RuntimeConfiguration.decodeTuning(family: .qwen36MTP, weightBits: 4)
        #expect(p.expertCacheBudgetBytes == f.expertCacheBudgetBytes)
        #expect(p.prefetchDepth == f.prefetchDepth)
        #expect(p.prefillChunkTokens == nil)
        #expect(p.sampling == GenerationDefaults.forFamily(.qwen36MTP))
    }

    @Test func environmentOverridesTheTable() {
        let env = [
            "EMONE_ROUTER_TOPK_SIMD": "0", "EMONE_HC_FUSED": "1",
            "EMONE_PREDICTIVE_PREFETCH": "1",
            "EMONE_QSA_GPU_SELECT": "verify",
        ]
        let p = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4, environment: env)
        #expect(!p.routerTopKSimd)
        #expect(p.hcFused)
        #expect(p.qsaGPUSelect)
        let off = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4,
            environment: ["EMONE_PREDICTIVE_PREFETCH": "0"])
        #expect(off.prefetchDepth == 0)

        // The prefill switches go both ways: off where a row ships them on,
        // on where it does not.
        let q38Off = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash, weightBits: 4,
            environment: [
                "EMONE_PREFILL_MPP_WIDE": "0", "EMONE_PREFILL_ROUTED_MPP": "0",
                "EMONE_PREFILL_GDN_CHUNK": "0", "EMONE_PREFILL_QSA_FLASH": "0",
            ])
        #expect(!q38Off.prefillWideMPP && !q38Off.prefillRoutedMPP)
        #expect(!q38Off.prefillGDNChunked && !q38Off.prefillQSAFlash)
        let q36On = ModelProfile.resolve(
            modelID: "qwen3.6-35b-a3b", family: .qwen36, weightBits: 4,
            environment: [
                "EMONE_PREFILL_MPP_WIDE": "1", "EMONE_PREFILL_ROUTED_MPP": "1",
                "EMONE_PREFILL_GDN_CHUNK": "1", "EMONE_PREFILL_QSA_FLASH": "1",
            ])
        #expect(q36On.prefillWideMPP && q36On.prefillRoutedMPP)
        #expect(q36On.prefillGDNChunked && q36On.prefillQSAFlash)
    }

    @Test func theRowDecidesWhetherTheCacheStaysWired() {
        // The tri-state `EMONE_KEEP_WIRED` override is gone: it measured a
        // wash on decode (-0.37%) and the row's own value is the decision, so
        // every streaming row keeps its cache wired and a dense row does not.
        let streaming = ModelProfile.resolve(
            modelID: "qwen3.8-flash-next", family: .qwen38flash,
            weightBits: 4, environment: [:])
        #expect(streaming.keepExpertCacheWired, "the row wires it")
        let dense = ModelProfile.resolve(
            modelID: "qwen3.5-4b", family: .qwen35Dense,
            weightBits: 4, environment: [:])
        #expect(!dense.keepExpertCacheWired, "a dense install has no routed-expert cache")
    }

    @Test func summaryNamesTheKeyAndEveryKnob() {
        let p = ModelProfile.resolve(
            modelID: "qwen-agentworld", family: .qwen36, weightBits: 8, environment: [:])
        for needle in [
            "model=qwen-agentworld", "bits=8", "tabled", "budget=", "prefetch=1",
            "chunk=4096", "topk_simd=true", "hc_fused=false", "keep_wired=true",
            "mpp_wide=false", "routed_mpp=false", "gdn_chunk=false",
            "qsa_flash=false", "routed_qmm=false", "dense_qmm=false",
        ] {
            #expect(p.summary.contains(needle), Comment(rawValue: needle))
        }
    }

    /// Qwen 4 4-bit holds its whole expert set, as Qwen 3.6 4-bit does (same
    /// MoE shape), and its cache stays wired; nothing that moves numerics
    /// changes from the family default it ran on before (TinyTitan-24n).
    @Test func qwen4FourBitHoldsEveryExpertAndRunsTheCheckedKernels() {
        let row = ModelProfile.resolve(
            modelID: "qwen4-35b-a3b-4bit", family: .qwen38flash, weightBits: 4,
            environment: [:])
        let family = ModelProfile.resolve(
            modelID: "not-a-tabled-model", family: .qwen38flash, weightBits: 4,
            environment: [:])
        #expect(row.isTabled && row.key == ModelProfile.Key("qwen4-35b-a3b", 4))
        #expect(row.expertCacheBudgetBytes == 17 << 30)
        #expect(row.expertCacheBudgetBytes >= 256 * 40 * 1_770_000, "every expert fits")
        #expect(row.keepExpertCacheWired)
        #expect(!family.keepExpertCacheWired)
        // Verified to select the same keys as the CPU path.
        #expect(row.qsaGPUSelect)
        // The nine prefill switches its surprisal A/B covered.
        #expect(
            row.prefillWideMPP && row.prefillRoutedMPP && row.prefillGDNChunked
                && row.prefillQSAFlash && row.prefillRoutedQMM && row.prefillDenseQMM
                && row.prefillDenseFlash && row.prefillQSAPacked && row.prefillRouterLogits)
        // Measured and left off.
        #expect(!row.hcFused && !row.decodeLong)
        // The chunk stays the family's: at the 1M context it must fit QSA's
        // 32-bit index, which the family default already does.
        #expect(row.prefillChunkTokens == family.prefillChunkTokens)
        #expect(row.prefetchDepth == family.prefetchDepth)
        #expect(row.sampling == family.sampling)
        #expect(row.routerTopKSimd == family.routerTopKSimd)
        #expect(row.attentionSimdPartial == family.attentionSimdPartial)
        let eight = ModelProfile.resolve(
            modelID: "qwen4-35b-a3b-8bit", family: .qwen38flash, weightBits: 8,
            environment: [:])
        #expect(!eight.isTabled, "8-bit is not measured yet")
    }
}
