import Foundation
import Metal
import Testing

@testable import Emone
@testable import EmoneCLICore

/// The GPU DFlash drafter against the CPU reference, on a tiny synthetic
/// drafter over the synthetic qwen toy target (64 wide, 1024 tokens, 4-bit
/// head): the same context and block give final-normed rows that agree to
/// fp16 rounding, the GPU's picks are the target head's argmax of its own
/// rows, and a second pass after more context still agrees. Loads no model.
@Suite struct DFlashDrafterGPUTests {
    private static let hidden = 64
    private static let featureLayers = [0, 2]
    private static let maskToken: Int32 = 7

    /// Weights on a 1/1024 grid within +-0.125 and norm weights on a 1/128
    /// grid near 1: exact in bf16, so the GPU's bf16 copy is the CPU's fp32.
    private static func drafterDirectory(layerTypes: [String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dflash-gpu-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let h = hidden
        let (qDim, kvDim, f) = (2 * 128, 128, 96)
        let config: [String: Any] = [
            "hidden_size": h, "num_hidden_layers": layerTypes.count, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": f,
            "rms_norm_eps": 1e-6, "rope_theta": 10_000.0, "layer_types": layerTypes,
            "sliding_window": 3,
            "dflash_config": [
                "target_layer_ids": featureLayers, "mask_token_id": Int(maskToken),
                "block_size": 4,
            ],
        ]
        try JSONSerialization.data(withJSONObject: config).write(
            to: dir.appendingPathComponent("config.json"))
        var shapes: [(String, [Int])] = [
            ("fc.weight", [h, h * featureLayers.count]), ("hidden_norm.weight", [h]),
            ("norm.weight", [h]),
        ]
        for l in layerTypes.indices {
            let p = "layers.\(l)."
            shapes += [
                (p + "input_layernorm.weight", [h]), (p + "post_attention_layernorm.weight", [h]),
                (p + "self_attn.q_proj.weight", [qDim, h]), (p + "self_attn.k_proj.weight", [kvDim, h]),
                (p + "self_attn.v_proj.weight", [kvDim, h]), (p + "self_attn.o_proj.weight", [h, qDim]),
                (p + "self_attn.q_norm.weight", [128]), (p + "self_attn.k_norm.weight", [128]),
                (p + "mlp.gate_proj.weight", [f, h]), (p + "mlp.up_proj.weight", [f, h]),
                (p + "mlp.down_proj.weight", [h, f]),
            ]
        }
        var state: UInt64 = 0x5EED
        func next(_ span: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(2 * span + 1)) - span
        }
        var header: [String: Any] = [:]
        var payload = Data()
        for (name, shape) in shapes {
            let count = shape.reduce(1, *)
            let isNorm = name.hasSuffix("norm.weight")
            let values: [Float] = (0..<count).map { _ in
                isNorm ? 1 + Float(next(16)) / 128 : Float(next(128)) / 1024
            }
            header[name] = [
                "dtype": "F32", "shape": shape,
                "data_offsets": [payload.count, payload.count + count * 4],
            ]
            values.withUnsafeBytes { payload.append(contentsOf: $0) }
        }
        var json = try JSONSerialization.data(withJSONObject: header)
        while json.count % 8 != 0 { json.append(UInt8(ascii: " ")) }
        var file = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(payload)
        try file.write(to: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    /// `count` feature rows, fp16-exact, as the CPU drafter takes them.
    private static func features(_ count: Int, seed: Float) -> [[Float]] {
        let width = hidden * featureLayers.count
        return (0..<count).map { r in
            (0..<width).map { Float(Float16(sin(Float(r * width + $0) * 0.37 + seed) * 2)) }
        }
    }

    /// Writes `rows` into the session's feature rows `0 ..< rows.count`.
    private static func load(
        _ rows: [[Float]], into session: SpeculativeBlockSession, ctx: MetalContext
    ) throws {
        let values = rows.flatMap { $0 }.map { Float16($0) }
        let bytes = values.count * MemoryLayout<Float16>.stride
        let staging = try #require(
            values.withUnsafeBytes { raw in
                raw.baseAddress.flatMap {
                    ctx.device.makeBuffer(bytes: $0, length: bytes, options: .storageModeShared)
                }
            })
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let blit = try #require(cb.blitEncoder())
        blit.copy(
            from: staging, sourceOffset: 0, to: session.features, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cb.commitEncoded()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
    }

    private static func expectSamePicks(
        _ picks: [(id: Int32, prob: Float)], _ head: [(id: Int32, prob: Float)]
    ) {
        #expect(picks.count == head.count)
        for (pick, top) in zip(picks, head) {
            #expect(abs(pick.prob - top.prob) < 5e-3, "pick \(pick) against \(top)")
            if pick.id != top.id {
                // Only a near-tie may differ.
                #expect(abs(pick.prob - top.prob) < 1e-3, "pick \(pick) against \(top)")
            }
        }
    }

    private static func maxDifference(_ a: [[Float]], _ b: [[Float]]) -> Float {
        var worst: Float = 0
        for (x, y) in zip(a, b) {
            for (u, v) in zip(x, y) { worst = max(worst, abs(u - v)) }
        }
        return worst
    }

    @Test(arguments: [
        ["sliding_attention", "full_attention"], ["full_attention", "sliding_attention"],
    ])
    func gpuDrafterMatchesTheCPUReference(layerTypes: [String]) throws {
        let toy = try QwenToySynthetic.write(weightBits: 4)
        let drafterDir = try Self.drafterDirectory(layerTypes: layerTypes)
        defer {
            try? FileManager.default.removeItem(at: toy)
            try? FileManager.default.removeItem(at: drafterDir)
        }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy, device: ctx.device, expecting: .qwenToy())
        let runner = try RealForwardRunner(
            model: model, context: ctx, maxContext: 128,
            runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true))
        let vocab = runner.cfg.vocabSize
        let session = try SpeculativeBlockSession(
            runner: runner, maxRows: 4, featureLayers: Self.featureLayers,
            featureRowCapacity: 8, samplingVocab: vocab, logitSoftcap: 0)
        // Armed as `makeSpeculativeBlockSession` arms it (which also needs
        // EMONE_VERIFY_ROWS), so the draft head takes the tiled QMM.
        runner.speculativeBlock = session
        let gpu = try DFlashDrafter(
            directory: drafterDir, runner: runner, session: session, maxContext: 64,
            samplingVocab: vocab)
        let cpu = try DFlashDrafterCPU(directory: drafterDir)

        // Pass 1: five context positions (more than the window), then a block.
        let first = Self.features(5, seed: 0.1)
        try Self.load(first, into: session, ctx: ctx)
        try gpu.appendContext(rows: first.count)
        cpu.appendContext(first)
        let picks = try gpu.draft(lastToken: 11, headRows: 3)
        let gpuRows = try gpu.readFinalRows(3)
        let mask = Self.maskToken
        let cpuRows = cpu.draft(try runner.probeEmbeddingRows([11, mask, mask, mask]))
        #expect(cpuRows.count == 3)
        #expect(gpuRows.allSatisfy { row in row.contains { $0 != 0 } })
        #expect(Self.maxDifference(gpuRows, cpuRows) < 0.03, "final rows, pass 1")
        // The picks are the target head's argmax of the GPU's rows. The draft
        // head is the tiled QMM, which rounds differently from the probe's
        // GEMV, so a pick may differ only on a near-tie.
        let head = try runner.probeHeadTop(gpuRows)
        Self.expectSamePicks(picks, head)

        // Pass 2: two more positions kept, drafted in one command buffer. The
        // block's own K/V rows from pass 1 must not leak into the context.
        let second = Self.features(2, seed: 0.7)
        try Self.load(second, into: session, ctx: ctx)
        let picks2 = try gpu.appendAndDraft(contextRows: second.count, lastToken: 23, headRows: 2)
        cpu.appendContext(second)
        #expect(gpu.contextCount == 7)
        let gpuRows2 = try gpu.readFinalRows(2)
        let cpuRows2 = Array(cpu.draft(try runner.probeEmbeddingRows([23, mask, mask, mask]))[0..<2])
        #expect(Self.maxDifference(gpuRows2, cpuRows2) < 0.03, "final rows, pass 2")
        Self.expectSamePicks(picks2, try runner.probeHeadTop(gpuRows2))
    }
}

/// `dflash-run`'s pure pieces.
@Suite struct DFlashRunCommandTests {
    @Test func parsesPolicies() {
        let block = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--policy", "block:8",
            "--max-rows", "4",
        ])
        #expect(block?.policy == .block(8))
        #expect(block?.maxRows == 8, "a block wider than --max-rows widens it")
        let evict = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            "--decode-ms", "17",
        ])
        #expect(evict?.policy == .evict)
        #expect(evict?.maxRows == 16)
        // EVICT needs the cost table and the decode time.
        #expect(DFlashRunCommand.parse(["--model", "m", "--drafter", "d", "--prompts", "p"]) == nil)
        #expect(
            DFlashRunCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--policy", "block:17",
            ]) == nil)
    }

    @Test func acceptsTheMatchingPrefixOnly() {
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [1, 2, 3], picks: [1, 2, 3, 4]) == 3)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [1, 2, 3], picks: [1, 9, 3, 4]) == 1)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [5], picks: [1, 2]) == 0)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [], picks: [1]) == 0)
    }

    @Test func findsTheFirstDifference() {
        #expect(DFlashRunCommand.firstDifference([1, 2, 3], [1, 2, 3]) == nil)
        #expect(DFlashRunCommand.firstDifference([1, 2, 3], [1, 5, 3]) == 1)
        #expect(DFlashRunCommand.firstDifference([1, 2], [1, 2, 3]) == 2)
        #expect(DFlashRunCommand.firstDifference([], []) == nil)
    }
}
