import Foundation
import Metal
import Testing

@testable import Emone
@testable import EmoneCLICore

/// The skinny GEMM tests' shapes (n, k, m, residual): K long enough that
/// every slice walks several steps (and an uneven split), rows short of 16,
/// and the residual added in place.
private let dflashSkinnyShapes = [
    (64, 2_048, 16, false), (96, 1_056, 5, true), (32, 64, 1, true),
]

/// The GPU DFlash drafter against the CPU reference, on a tiny synthetic
/// drafter over the synthetic qwen toy target (64 wide, 1024 tokens, 4-bit
/// head): the same context and block give final-normed rows that agree to
/// fp16 rounding, the GPU's picks are the target head's argmax of its own
/// rows, and a second pass after more context still agrees; for each draft
/// head and with split-K on and off. Loads no model.
@Suite struct DFlashDrafterGPUTests {
    /// A draft head, whether the drafter's products take the skinny kernel
    /// or the tiled one (and then whether they split K), and the attention
    /// layout.
    enum Variant: String, CaseIterable, Sendable {
        case rowsSplit, qmm16Split, qmmWhole, exactSplit, qmm16Skinny, qmm16PerHead, qmm16Group2
        /// 4-bit projections, on weights the 4-bit format holds exactly.
        case qmm16Q4
        /// The skinny products on one concurrent encoder.
        case qmm16Concurrent

        var head: SpeculativeBlockSession.DraftHeadMode {
            switch self {
            case .rowsSplit: .rows
            case .qmm16Split, .qmm16Skinny, .qmm16PerHead, .qmm16Group2, .qmm16Q4,
                .qmm16Concurrent:
                .qmm16
            case .qmmWhole: .qmm
            case .exactSplit: .exact
            }
        }

        var splitK: Bool { self != .qmmWhole }
        var skinny: Bool { [.qmm16Skinny, .qmm16Q4, .qmm16Concurrent].contains(self) }
        var concurrent: Bool { self == .qmm16Concurrent }
        var weights: DFlashDrafter.WeightFormat { self == .qmm16Q4 ? .q4 : .bf16 }
        var attention: DFlashDrafter.AttentionLayout {
            switch self {
            case .qmm16PerHead: .head
            case .qmm16Group2: .group2
            default: .group
            }
        }
    }

    private static let hidden = 64
    static let featureLayers = [0, 2]
    private static let maskToken: Int32 = 7

    /// Weights on a 1/1024 grid within +-0.125 and norm weights on a 1/128
    /// grid near 1: exact in bf16, so the GPU's bf16 copy is the CPU's fp32.
    /// `q4Exact`: each run of 64 weights along a row is instead 16 levels
    /// from its lowest, a power-of-two step apart, with both ends present,
    /// so the 4-bit copy holds them exactly too.
    static func drafterDirectory(layerTypes: [String], q4Exact: Bool = false) throws -> URL {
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
                (p + "input_layernorm.weight", [h]),
                (p + "post_attention_layernorm.weight", [h]),
                (p + "self_attn.q_proj.weight", [qDim, h]),
                (p + "self_attn.k_proj.weight", [kvDim, h]),
                (p + "self_attn.v_proj.weight", [kvDim, h]),
                (p + "self_attn.o_proj.weight", [h, qDim]),
                (p + "self_attn.q_norm.weight", [128]),
                (p + "self_attn.k_norm.weight", [128]),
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
            var values: [Float] = (0..<count).map { _ in
                isNorm ? 1 + Float(next(16)) / 128 : Float(next(128)) / 1024
            }
            if q4Exact, !isNorm {
                let k = shape.last ?? count
                var low: Float = 0
                var step: Float = 0
                for i in 0..<count {
                    let column = i % k
                    if column % 64 == 0 {
                        low = Float(next(48)) / 1024
                        step = Float(1 + abs(next(1))) / 1024
                    }
                    let level: Int
                    switch column % 64 {
                    case 0: level = 0
                    case 1: level = 15
                    default: level = min(15, next(8) + 8)
                    }
                    values[i] = low + Float(level) * step
                }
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

    /// A toy runner armed with a session, as `makeSpeculativeBlockSession`
    /// arms it (which also needs EMONE_VERIFY_ROWS). The caller removes the
    /// returned directory.
    private static func toySession(
        maxRows: Int
    ) throws -> (URL, MetalContext, RealForwardRunner, SpeculativeBlockSession) {
        let toy = try QwenToySynthetic.write(weightBits: 4)
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy, device: ctx.device, expecting: .qwenToy())
        let runner = try RealForwardRunner(
            model: model, context: ctx, maxContext: 128,
            runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true))
        let session = try SpeculativeBlockSession(
            runner: runner, maxRows: maxRows, featureLayers: featureLayers,
            featureRowCapacity: 16, samplingVocab: runner.cfg.vocabSize, logitSoftcap: 0)
        runner.speculativeBlock = session
        return (toy, ctx, runner, session)
    }

    /// The fast draft heads against the decode GEMV on eleven rows (`rows`:
    /// two dispatches of eight and three; `qmm16`: one 16-row tile): the same
    /// logits to fp16 rounding (the tiles dequantize the weights to half).
    @Test(arguments: [SpeculativeBlockSession.DraftHeadMode.rows, .qmm16])
    func fastHeadMatchesTheExactHead(mode: SpeculativeBlockSession.DraftHeadMode) throws {
        let (toy, ctx, runner, session) = try Self.toySession(maxRows: 4)
        defer { try? FileManager.default.removeItem(at: toy) }
        let vocab = runner.cfg.vocabSize
        let h = runner.cfg.hiddenSize
        let rows = 11
        let values = (0..<(rows * h)).map { Float16(sin(Float($0) * 0.61) * 1.5) }
        let x = try #require(
            values.withUnsafeBytes { raw in
                raw.baseAddress.flatMap {
                    ctx.device.makeBuffer(
                        bytes: $0, length: raw.count, options: .storageModeShared)
                }
            })
        func logits(_ mode: SpeculativeBlockSession.DraftHeadMode) throws -> [Float] {
            session.draftHeadMode = mode
            let out = try #require(
                ctx.device.makeBuffer(
                    length: rows * vocab * MemoryLayout<Float16>.stride,
                    options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try runner.encodeLMHeadRows(commandBuffer: cb, x: x, rows: rows, logits: out)
            cb.commitEncoded()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let base = out.contents().bindMemory(to: Float16.self, capacity: rows * vocab)
            return (0..<(rows * vocab)).map { Float(base[$0]) }
        }
        let fast = try logits(mode)
        let exact = try logits(.exact)
        let scale = exact.map { abs($0) }.max() ?? 0
        #expect(scale > 0)
        var worst: Float = 0
        for (a, b) in zip(fast, exact) { worst = max(worst, abs(a - b)) }
        #expect(worst <= 0.01 * scale, "worst difference \(worst) against logits up to \(scale)")
    }

    /// A head over the first ids only (`EMONE_DFLASH_HEAD_VOCAB`): each
    /// head's logits for those ids are its full-width logits' first columns,
    /// bit for bit, in rows `vocab` wide.
    @Test(arguments: [SpeculativeBlockSession.DraftHeadMode.rows, .qmm16, .exact])
    func narrowHeadIsTheFullHeadsPrefix(mode: SpeculativeBlockSession.DraftHeadMode) throws {
        let (toy, ctx, runner, session) = try Self.toySession(maxRows: 4)
        defer { try? FileManager.default.removeItem(at: toy) }
        session.draftHeadMode = mode
        let vocab = runner.cfg.vocabSize
        let narrow = vocab / 2
        let h = runner.cfg.hiddenSize
        let rows = 5
        let values = (0..<(rows * h)).map { Float16(cos(Float($0) * 0.43) * 1.5) }
        let x = try #require(
            values.withUnsafeBytes { raw in
                raw.baseAddress.flatMap {
                    ctx.device.makeBuffer(
                        bytes: $0, length: raw.count, options: .storageModeShared)
                }
            })
        func logits(_ width: Int?) throws -> [UInt16] {
            let n = width ?? vocab
            let out = try #require(
                ctx.device.makeBuffer(
                    length: rows * n * MemoryLayout<Float16>.stride, options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try runner.encodeLMHeadRows(
                commandBuffer: cb, x: x, rows: rows, logits: out, vocab: width)
            cb.commitEncoded()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let base = out.contents().bindMemory(to: UInt16.self, capacity: rows * n)
            return Array(UnsafeBufferPointer(start: base, count: rows * n))
        }
        let full = try logits(nil)
        let prefix = try logits(narrow)
        for r in 0..<rows {
            #expect(
                Array(prefix[(r * narrow)..<((r + 1) * narrow)])
                    == Array(full[(r * vocab)..<(r * vocab + narrow)]), "row \(r)")
        }
    }

    @Test func readsTheDraftHeadWidth() {
        func width(_ text: String?) -> Int {
            DFlashDrafter.configuredHeadVocab(
                vocab: 248_320, environment: text.map { ["EMONE_DFLASH_HEAD_VOCAB": $0] } ?? [:])
        }
        #expect(width(nil) == DFlashDrafter.defaultHeadVocab)
        #expect(width("32768") == 32_768)
        #expect(width("40000") == 40_000)
        #expect(width("39999") == 39_936)
        #expect(width("248320") == 248_320)
        #expect(width("999999") == 248_320)
        #expect(width("32") == DFlashDrafter.defaultHeadVocab)
        #expect(width("lots") == DFlashDrafter.defaultHeadVocab)
        // A vocabulary narrower than the default keeps its whole head.
        #expect(DFlashDrafter.configuredHeadVocab(vocab: 1_024, environment: [:]) == 1_024)
    }

    /// One skinny product on `kernel`, from inputs on coarse grids (exact in
    /// bf16 and fp16): the weights, inputs and starting output as floats, and
    /// the output's fp16 bits.
    static func skinnyProduct(
        n: Int, k: Int, m: Int, residual: Bool, kernel: DFlashSkinnyKernel
    ) throws -> (weights: [Float], inputs: [Float], start: [Float], out: [UInt16]) {
        let ctx = try MetalContext()
        let device = ctx.device
        let kernels = try SpeculativeKernels(device: device, skinny: kernel)
        let weights = (0..<(n * k)).map { Float((($0 * 37 + 11) % 257) - 128) / 1024 }
        let inputs = (0..<(m * k)).map { Float((($0 * 53 + 5) % 129) - 64) / 64 }
        let start = (0..<(m * n)).map { Float((($0 * 29 + 3) % 33) - 16) / 8 }
        let wBits = weights.map { UInt16($0.bitPattern >> 16) }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(
                values.withUnsafeBytes { raw in
                    raw.baseAddress.flatMap {
                        device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
                    }
                })
        }
        let w = try buffer(wBits)
        let x = try buffer(inputs.map { Float16($0) })
        let y = try buffer(start.map { Float16($0) })
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try DFlashDrafter.encodeSkinnyGEMM(
            cb, kernels: kernels, weight: w, x: x, xOffset: 0, xStride: k, y: y, yOffset: 0,
            yStride: n, n: n, k: k, m: m, addResidual: residual)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let bits = y.contents().bindMemory(to: UInt16.self, capacity: m * n)
        return (weights, inputs, start, Array(UnsafeBufferPointer(start: bits, count: m * n)))
    }

    /// Each skinny kernel against a double-precision reference.
    @Test(arguments: dflashSkinnyShapes.indices, DFlashSkinnyKernel.allCases)
    func skinnyGEMMMatchesTheReference(shape: Int, kernel: DFlashSkinnyKernel) throws {
        let (n, k, m, residual) = dflashSkinnyShapes[shape]
        let (weights, inputs, start, bits) = try Self.skinnyProduct(
            n: n, k: k, m: m, residual: residual, kernel: kernel)
        let out = bits.map { Float16(bitPattern: $0) }
        var worst = 0.0
        var largest = 0.0
        for r in 0..<m {
            for c in 0..<n {
                var sum = residual ? Double(start[r * n + c]) : 0
                for i in 0..<k { sum += Double(inputs[r * k + i]) * Double(weights[c * k + i]) }
                worst = max(worst, abs(Double(out[r * n + c]) - sum))
                largest = max(largest, abs(sum))
            }
        }
        #expect(largest > 0.5)
        // fp16 output: half an ulp of the largest value, with room for fp32 sums.
        #expect(worst <= largest / 1024 + 1e-3, "worst \(worst) against values up to \(largest)")
    }

    /// Reading X at another time moves no value: `grouped` and `ahead` give
    /// `dflash_gemm_bf16_skinny`'s bits.
    @Test(arguments: dflashSkinnyShapes.indices, [DFlashSkinnyKernel.grouped, .ahead])
    func sameSlicesKeepTheRuntimeKernelsBits(shape: Int, kernel: DFlashSkinnyKernel) throws {
        let (n, k, m, residual) = dflashSkinnyShapes[shape]
        let prod = try Self.skinnyProduct(n: n, k: k, m: m, residual: residual, kernel: .prod)
        let other = try Self.skinnyProduct(n: n, k: k, m: m, residual: residual, kernel: kernel)
        #expect(other.out == prod.out)
    }

    /// The drafter's load-time quantizer makes the fixture quantizer's rows
    /// bit for bit: packed nibbles, scales and biases, over groups that are
    /// spread out, narrow, constant and all negative.
    @Test func quantizesAsTheFixtureQuantizerDoes() {
        let n = 3
        let k = 256
        var state: UInt64 = 0xC0FFEE
        func random() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int((state >> 33) % 2001) - 1000) / 997
        }
        var values = (0..<(n * k)).map { _ in random() }
        for i in 64..<128 { values[i] = values[i] * 1e-3 + 0.25 }  // narrow
        for i in 128..<192 { values[i] = -0.375 }  // constant
        for i in 192..<256 { values[i] = -abs(values[i]) - 2 }  // all negative
        let bits = values.map { Quantization.bf16Bits($0) }
        let groups = k / Quantization.groupSize
        let source = UnsafeMutablePointer<UInt16>.allocate(capacity: n * k)
        let packedWords = UnsafeMutablePointer<UInt32>.allocate(capacity: n * k / 8)
        let scaleBits = UnsafeMutablePointer<UInt16>.allocate(capacity: n * groups)
        let biasBits = UnsafeMutablePointer<UInt16>.allocate(capacity: n * groups)
        defer {
            source.deallocate()
            packedWords.deallocate()
            scaleBits.deallocate()
            biasBits.deallocate()
        }
        source.initialize(from: bits, count: n * k)
        packedWords.initialize(repeating: 0, count: n * k / 8)
        scaleBits.initialize(repeating: 0, count: n * groups)
        biasBits.initialize(repeating: 0, count: n * groups)
        DFlashDrafter.quantizeQ4(
            bits: source, n: n, k: k, packed: packedWords, scales: scaleBits, biases: biasBits)
        let packed = Array(UnsafeBufferPointer(start: packedWords, count: n * k / 8))
        let scales = Array(UnsafeBufferPointer(start: scaleBits, count: n * groups))
        let biases = Array(UnsafeBufferPointer(start: biasBits, count: n * groups))
        for row in 0..<n {
            let floats = bits[(row * k)..<((row + 1) * k)].map { Quantization.bf16ToFloat($0) }
            let reference = Quantization.quantizeInt4Affine(floats)
            let words = packed[(row * k / 8)..<((row + 1) * k / 8)]
            let bytes = words.flatMap { word in (0..<4).map { UInt8((word >> (8 * $0)) & 0xFF) } }
            #expect(bytes == reference.packed, "row \(row) packed")
            #expect(Array(scales[(row * groups)..<((row + 1) * groups)]) == reference.scales)
            #expect(Array(biases[(row * groups)..<((row + 1) * groups)]) == reference.biases)
        }
    }

    /// The 4-bit skinny product against a double-precision reference on the
    /// dequantized weights: K long enough that every slice walks several
    /// steps, an uneven split that leaves slices empty, one group, rows short
    /// of 16, and the residual added in place.
    @Test(
        arguments: [(64, 2_048, 16, false), (96, 1_088, 5, true), (32, 64, 1, true)])
    func q4SkinnyGEMMMatchesTheReference(n: Int, k: Int, m: Int, residual: Bool) throws {
        let ctx = try MetalContext()
        let device = ctx.device
        let kernels = try SpeculativeKernels(device: device)
        let weights = (0..<(n * k)).map { Float((($0 * 37 + 11) % 257) - 128) / 1024 }
        let inputs = (0..<(m * k)).map { Float((($0 * 53 + 5) % 129) - 64) / 64 }
        let start = (0..<(m * n)).map { Float((($0 * 29 + 3) % 33) - 16) / 8 }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(
                values.withUnsafeBytes { raw in
                    raw.baseAddress.flatMap {
                        device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
                    }
                })
        }
        let bf16 = try buffer(weights.map { UInt16($0.bitPattern >> 16) })
        #expect(DFlashDrafter.q4Accepts(n: n, k: k))
        let q4 = try DFlashDrafter.quantizeQ4(bf16, n: n, k: k, device: device, label: "test")
        let x = try buffer(inputs.map { Float16($0) })
        let y = try buffer(start.map { Float16($0) })
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try DFlashDrafter.encodeQ4SkinnyGEMM(
            cb, kernels: kernels, weight: q4, x: x, xOffset: 0, xStride: k, y: y, yOffset: 0,
            yStride: n, n: n, k: k, m: m, addResidual: residual)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        // The weights the kernel multiplies: q * scale + bias per group.
        let groups = k / Quantization.groupSize
        let words = q4.packed.contents().bindMemory(to: UInt32.self, capacity: n * k / 8)
        let scales = q4.scales.contents().bindMemory(to: UInt16.self, capacity: n * groups)
        let biases = q4.biases.contents().bindMemory(to: UInt16.self, capacity: n * groups)
        var dequantized = [Double](repeating: 0, count: n * k)
        var quantizationError = 0.0
        for c in 0..<n {
            for i in 0..<k {
                let q = (words[(c * k + i) / 8] >> (4 * UInt32(i % 8))) & 0xF
                let g = c * groups + i / Quantization.groupSize
                let w =
                    Double(q) * Double(Quantization.bf16ToFloat(scales[g]))
                    + Double(Quantization.bf16ToFloat(biases[g]))
                dequantized[c * k + i] = w
                quantizationError = max(quantizationError, abs(w - Double(weights[c * k + i])))
            }
        }
        // Half a step of the widest group (0.25 / 15) at most.
        #expect(quantizationError <= 0.25 / 30 + 1e-6, "quantization error \(quantizationError)")
        let out = y.contents().bindMemory(to: Float16.self, capacity: m * n)
        var worst = 0.0
        var largest = 0.0
        for r in 0..<m {
            for c in 0..<n {
                var sum = residual ? Double(start[r * n + c]) : 0
                for i in 0..<k { sum += Double(inputs[r * k + i]) * dequantized[c * k + i] }
                worst = max(worst, abs(Double(out[r * n + c]) - sum))
                largest = max(largest, abs(sum))
            }
        }
        #expect(largest > 0.5)
        // fp16 output: half an ulp of the largest value, with room for fp32 sums.
        #expect(worst <= largest / 1024 + 1e-3, "worst \(worst) against values up to \(largest)")
    }

    /// The grouped attention layouts against the per-head one: the same
    /// keys, softmax and merge per query, so a value may move only where fast
    /// math contracts the same sums differently (measured on the M1 Max: 2 to
    /// 6 values of 8K to 16K, an fp16 ulp or two). Four query heads to a K/V
    /// head (the drafter's shape), two and one; a
    /// full block and an odd one (a short last threadgroup under `group2`);
    /// causal with a window the context outruns, so the walk starts past key
    /// 0, causal without one, and a full layer. Outputs start as NaN, so a
    /// value the grouped kernel never wrote can't pass.
    @Test(
        arguments: [
            (8, 2, 40, 16, true, 24), (8, 2, 37, 5, true, 24), (8, 2, 40, 16, false, 0),
            (4, 2, 9, 3, true, 0), (4, 4, 70, 16, true, 33),
        ])
    func groupedAttentionMatchesThePerHeadLayout(
        heads: Int, kvHeads: Int, context: Int, rows: Int, causal: Bool, window: Int
    ) throws {
        let ctx = try MetalContext()
        let device = ctx.device
        let kernels = try SpeculativeKernels(device: device)
        let group = try #require(DFlashDrafter.attentionGroup(heads: heads, kvHeads: kvHeads))
        // The grouped pipeline must run, or every layout would be the per-head one.
        for perGroup in 1...SpeculativeKernels.attentionRowsMax {
            let pipeline = try kernels.attentionGroup(group: group, rows: perGroup)
            #expect(pipeline.maxTotalThreadsPerThreadgroup >= 256)
        }
        let keys = context + rows
        var state = UInt64(heads * 7_919 + context * 31 + rows)
        func random() -> Float16 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float16(Float(Int(state >> 41) % 2_001 - 1_000) / 1_000)
        }
        func buffer(_ values: [Float16]) throws -> MTLBuffer {
            try #require(
                values.withUnsafeBytes { raw in
                    raw.baseAddress.flatMap {
                        device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
                    }
                })
        }
        let q = try buffer((0..<(rows * heads * 128)).map { _ in random() })
        let k = try buffer((0..<(keys * kvHeads * 128)).map { _ in random() })
        let v = try buffer((0..<(keys * kvHeads * 128)).map { _ in random() })
        let count = rows * heads * 128
        func run(_ layout: DFlashDrafter.AttentionLayout) throws -> [UInt16] {
            let out = try buffer([Float16](repeating: .nan, count: count))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try DFlashDrafter.encodeBlockAttention(
                cb, kernels: kernels, layout: layout, q: q, keys: k, values: v, out: out,
                heads: heads, kvHeads: kvHeads, context: context, rows: rows, causal: causal,
                window: window, scale: 1 / Float(128).squareRoot())
            cb.commitEncoded()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let base = out.contents().bindMemory(to: UInt16.self, capacity: count)
            return Array(UnsafeBufferPointer(start: base, count: count))
        }
        let perHead = try run(.head)
        #expect(perHead.allSatisfy { !Float16(bitPattern: $0).isNaN })
        #expect(perHead.contains { Float16(bitPattern: $0) != 0 })
        // fp16 bits in order of value, so a distance counts ulps across zero.
        func ordered(_ bits: UInt16) -> Int {
            bits & 0x8000 != 0 ? -Int(bits & 0x7FFF) : Int(bits)
        }
        for layout in [DFlashDrafter.AttentionLayout.group, .group2] {
            let grouped = try run(layout)
            let ulps = zip(perHead, grouped).map { abs(ordered($0) - ordered($1)) }
            let differing = ulps.filter { $0 != 0 }.count
            let worst = ulps.max() ?? 0
            #expect(worst <= 2, "\(layout): \(differing) of \(count) differ, worst \(worst) ulps")
            #expect(differing * 100 <= count, "\(layout): \(differing) of \(count) differ")
        }
    }

    /// The rows argmax kernels against the rule the sampler's greedy kernel
    /// follows (the lowest id among the maxima), over three tiles with ties
    /// inside a tile, across tiles, at a tile edge, and a row of all equal.
    @Test func argmaxRowsTakesTheLowestIdOfTheMaxima() throws {
        let ctx = try MetalContext()
        let kernels = try SpeculativeKernels(device: ctx.device)
        let v = 10_000
        let tiles = (v + SpeculativeKernels.argmaxTile - 1) / SpeculativeKernels.argmaxTile
        var state: UInt64 = 0xA5
        func random() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / Float(1 << 24) * 0.5
        }
        var rows: [[Float16]] = []
        var row = (0..<v).map { _ in Float16(random()) }
        row[7000] = 0.75
        row[300] = 0.75
        row[9000] = 0.75
        rows.append(row)  // across tiles: 300
        row = (0..<v).map { _ in Float16(random()) }
        row[4095] = 0.875
        row[4096] = 0.875
        rows.append(row)  // at a tile edge: 4095
        row = (0..<v).map { _ in Float16(random()) }
        row[5000] = 0.625
        row[4100] = 0.625
        rows.append(row)  // inside one tile: 4100
        rows.append([Float16](repeating: 0.25, count: v))  // all equal: 0
        rows.append((0..<v).map { _ in Float16(random()) })  // plain
        func reference(_ r: [Float16]) -> UInt32 {
            var best = 0
            for i in 1..<r.count where Float(r[i]) > Float(r[best]) { best = i }
            return UInt32(best)
        }
        let half = MemoryLayout<Float16>.stride
        let tileVal = try #require(
            ctx.device.makeBuffer(length: rows.count * tiles * 4, options: .storageModePrivate))
        let tileIdx = try #require(
            ctx.device.makeBuffer(length: rows.count * tiles * 4, options: .storageModePrivate))
        let picks = try #require(
            ctx.device.makeBuffer(length: rows.count * 4, options: .storageModeShared))
        var probs: [MTLBuffer] = []
        for r in rows {
            let made = try #require(
                r.withUnsafeBytes { raw in
                    raw.baseAddress.flatMap {
                        ctx.device.makeBuffer(
                            bytes: $0, length: v * half, options: .storageModeShared)
                    }
                })
            probs.append(made)
        }
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for (index, buffer) in probs.enumerated() {
            try kernels.encodeArgmaxTiles(
                cb, probs: buffer, v: v, row: index, tiles: tiles, tileVal: tileVal,
                tileIdx: tileIdx)
        }
        try kernels.encodeArgmaxRows(
            cb, rows: rows.count, tiles: tiles, tileVal: tileVal, tileIdx: tileIdx,
            picks: picks)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let got = picks.contents().bindMemory(to: UInt32.self, capacity: rows.count)
        #expect((0..<rows.count).map { got[$0] } == rows.map(reference))
        #expect((0..<4).map { got[$0] } == [300, 4095, 4100, 0])
    }

    /// A verify block's picks by the rows argmax equal the sampler's own,
    /// row by row, on logits with planted ties.
    @Test func greedyRowsPicksEqualTheSamplers() throws {
        let (toy, ctx, runner, session) = try Self.toySession(maxRows: 6)
        defer { try? FileManager.default.removeItem(at: toy) }
        let vocab = runner.cfg.vocabSize
        var state: UInt64 = 0x51
        for row in 0..<6 {
            let logits = session.rowLogits[row].contents()
                .bindMemory(to: Float16.self, capacity: vocab)
            for i in 0..<vocab {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                logits[i] = Float16(Float(state >> 40) / Float(1 << 24) * 8 - 4)
            }
            if row == 1 {
                logits[700] = 9
                logits[20] = 9
            }
            if row == 2 { for i in 0..<vocab { logits[i] = 1 } }
            if row == 3 { logits[vocab - 1] = 12 }
        }
        func picks(_ byRows: Bool) throws -> [Int32] {
            let cb = try #require(ctx.queue.makeCommandBuffer())
            if byRows {
                try runner.encodeSpeculativeGreedyRows(cb, session: session, rows: 6)
            } else {
                try runner.encodeSpeculativePicks(cb, session: session, rows: 6)
            }
            cb.commitEncoded()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            return byRows
                ? runner.readSpeculativeRowPicks(session, rows: 6)
                : runner.readSpeculativePicks(session, rows: 6)
        }
        let sampler = try picks(false)
        let rows = try picks(true)
        #expect(rows == sampler)
        #expect(sampler[1] == 20 && sampler[2] == 0 && Int(sampler[3]) == vocab - 1)
    }

    @Test(
        arguments: [
            ["sliding_attention", "full_attention"], ["full_attention", "sliding_attention"],
        ], Variant.allCases)
    func gpuDrafterMatchesTheCPUReference(layerTypes: [String], variant: Variant) throws {
        let toy = try QwenToySynthetic.write(weightBits: 4)
        let drafterDir = try Self.drafterDirectory(
            layerTypes: layerTypes, q4Exact: variant.weights == .q4)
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
        // EMONE_VERIFY_ROWS), so the draft head takes the variant's head.
        runner.speculativeBlock = session
        session.draftHeadMode = variant.head
        let gpu = try DFlashDrafter(
            directory: drafterDir, runner: runner, session: session, maxContext: 64,
            samplingVocab: vocab, weights: variant.weights)
        // `fc` and every layer's projections but `down_proj` (K = 96).
        #expect(gpu.quantizedProjections == (variant.weights == .q4 ? 1 + 6 * layerTypes.count : 0))
        // The toy's widths are a few K steps: let every product split.
        gpu.splitK = variant.splitK
        gpu.splitKMinSteps = 1
        gpu.skinny = variant.skinny
        gpu.concurrent = variant.concurrent
        gpu.attentionLayout = variant.attention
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
        // The picks are the target head's argmax of the GPU's rows. A draft
        // head other than the exact GEMV rounds differently from the probe,
        // so a pick may differ only on a near-tie.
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
        let cpuAll2 = cpu.draft(try runner.probeEmbeddingRows([23, mask, mask, mask]))
        let cpuRows2 = Array(cpuAll2[0..<2])
        #expect(Self.maxDifference(gpuRows2, cpuRows2) < 0.03, "final rows, pass 2")
        Self.expectSamePicks(picks2, try runner.probeHeadTop(gpuRows2))
    }

    /// On one concurrent encoder the drafter runs the same kernels on the
    /// same inputs, only side by side, and committed in pieces (a command
    /// buffer after the context and after each layer) only sooner: its rows
    /// and picks are the one serial command buffer's to the bit, context
    /// appends and blocks both.
    @Test(arguments: [["sliding_attention", "full_attention"]])
    func concurrentDraftIsTheSerialDraft(layerTypes: [String]) throws {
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
        runner.speculativeBlock = session
        session.draftHeadMode = .qmm16
        func drafter(concurrent: Bool, commitLayers: Int = 0) throws -> DFlashDrafter {
            let made = try DFlashDrafter(
                directory: drafterDir, runner: runner, session: session, maxContext: 64,
                samplingVocab: vocab, weights: .bf16)
            made.skinny = true
            made.concurrent = concurrent
            made.commitLayers = commitLayers
            return made
        }
        let serial = try drafter(concurrent: false)
        let side = try drafter(concurrent: true)
        let pieces = try drafter(concurrent: false, commitLayers: 1)
        func pass(
            _ d: DFlashDrafter, context: [[Float]], token: Int32
        ) throws -> (picks: [Int32], rows: [[Float]]) {
            try Self.load(context, into: session, ctx: ctx)
            let picks = try d.appendAndDraft(
                contextRows: context.count, lastToken: token, headRows: 3)
            return (picks.map { $0.id }, try d.readFinalRows(3))
        }
        for (index, (rows, token)) in [(5, Int32(11)), (2, 23), (1, 5)].enumerated() {
            let context = Self.features(rows, seed: 0.3 * Float(index + 1))
            let a = try pass(serial, context: context, token: token)
            let b = try pass(side, context: context, token: token)
            let c = try pass(pieces, context: context, token: token)
            #expect(a.picks == b.picks, "pass \(index)")
            #expect(a.rows == b.rows, "pass \(index)")
            #expect(a.picks == c.picks, "pass \(index) in pieces")
            #expect(a.rows == c.rows, "pass \(index) in pieces")
        }
        #expect(side.contextCount == serial.contextCount)
        #expect(pieces.contextCount == serial.contextCount)
        #expect(side.gpuTimedPasses == 3)
        #expect(pieces.gpuTimedPasses == 3 && pieces.passGPUMillis > 0)
        #expect(pieces.passEncodeMillis > 0)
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
        // EVICT needs the cost table and the decode time, which may be each
        // prompt's own.
        let bare = ["--model", "m", "--drafter", "d", "--prompts", "p"]
        #expect(DFlashRunCommand.parse(bare) == nil)
        let auto = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            "--decode-ms", "auto", "--online-cost",
        ])
        #expect(auto?.autoDecode == true)
        #expect(auto?.decodeMs == nil)
        #expect(auto?.onlineCost == true)
        #expect(auto?.stepAside == true, "stepping aside is on by default")
        let still = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            "--decode-ms", "17", "--step-aside", "off",
        ])
        #expect(still?.stepAside == false)
        #expect(auto?.plainStart == DFlashSpeculativeDecoder.Settings().plainStart)
        let eager = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            "--decode-ms", "17", "--plain-start", "0",
        ])
        #expect(eager?.plainStart == 0)
        #expect(eager?.trace == nil)
        #expect(eager?.oracle == false)
        let traced = DFlashRunCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            "--decode-ms", "auto", "--trace", "t.jsonl", "--oracle",
        ])
        #expect(traced?.trace == "t.jsonl")
        #expect(traced?.oracle == true)
        #expect(
            DFlashRunCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
                "--decode-ms", "17", "--plain-start", "-1",
            ]) == nil)
        #expect(
            DFlashRunCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
                "--decode-ms", "17", "--step-aside", "yes",
            ]) == nil)
        #expect(
            DFlashRunCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:17,16:109",
            ]) == nil)
        #expect(
            DFlashRunCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--policy", "block:17",
            ]) == nil)
    }

    @Test func printsAVerifyRowsLine() {
        var entry = SpeculativeBlockSession.VerifyRowsProfile()
        entry.passes = 2
        entry.wallMillis = 50
        #expect(
            DFlashRunCommand.verifyRowsLine(rows: 4, entry)
                == "VERIFY_ROWS\trows=4\tpasses=2\twall_ms=25.00")
        entry.busyMillis = 40
        entry.roleMillis = ["speculative_head": 1, "prefill_split_gdn_scan": 3]
        #expect(
            DFlashRunCommand.verifyRowsLine(rows: 4, entry)
                == "VERIFY_ROWS\trows=4\tpasses=2\twall_ms=25.00\tbusy_ms=20.00"
                + "\tgdn_scan=1.500\tspeculative_head=0.500")
    }

    @Test func acceptsTheMatchingPrefixOnly() {
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [1, 2, 3], picks: [1, 2, 3, 4]) == 3)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [1, 2, 3], picks: [1, 9, 3, 4]) == 1)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [5], picks: [1, 2]) == 0)
        #expect(DFlashRunCommand.acceptedDrafts(drafts: [], picks: [1]) == 0)
    }

    /// A stalled pass counts at twice its estimate, not at its own time;
    /// once ordinary passes outnumber it, the medians leave it out.
    @Test func capsAStalledPass() throws {
        let table = try #require(VerifyCostTable("2:20,4:30"))
        var online = DFlashRunCommand.OnlineCost(table: table, decodeMs: 14)
        online.record(rows: 4, ms: 300)
        // Counted as 60: scale 2, and 4 rows (60 * 4 + 60) / 5.
        #expect(abs(online.scale - 2) < 1e-9)
        #expect(abs(online.stepMs(rows: 4) - 60) < 1e-9)
        for _ in 0..<4 { online.record(rows: 4, ms: 30) }
        // Medians of [2, 1, 1, 1, 1] and [60, 30, 30, 30, 30].
        #expect(abs(online.scale - 1) < 1e-9)
        #expect(abs(online.stepMs(rows: 4) - 30) < 1e-9)
        // A one-row (decode) stall is capped the same way.
        online.record(rows: 1, ms: 1_000)
        #expect(abs(online.stepMs(rows: 1) - (14 * 4 + 28) / 5) < 1e-9)
    }

    /// A slow stretch (another process busy) shorter than half the window
    /// leaves the estimate where the ordinary passes put it, where a mean
    /// would carry it for the rest of the run; a lasting change moves it.
    @Test func ridesOutASlowStretch() throws {
        let table = try #require(VerifyCostTable("2:20,4:30"))
        var online = DFlashRunCommand.OnlineCost(table: table, decodeMs: 14)
        for _ in 0..<40 { online.record(rows: 4, ms: 27) }
        for _ in 0..<12 { online.record(rows: 4, ms: 45) }
        #expect(abs(online.stepMs(rows: 4) - 27) < 1e-9)
        #expect(abs(online.scale - 0.9) < 1e-9)
        for _ in 0..<DFlashRunCommand.OnlineCost.window { online.record(rows: 4, ms: 33) }
        #expect(abs(online.stepMs(rows: 4) - 33) < 1e-9)
        #expect(DFlashRunCommand.OnlineCost.median([3, 1, 2]) == 2)
        #expect(DFlashRunCommand.OnlineCost.median([4, 1, 2, 3]) == 2.5)
        #expect(DFlashRunCommand.OnlineCost.median([]) == nil)
    }

    @Test func learnsCostsFromThePrior() throws {
        let table = try #require(VerifyCostTable("2:20,4:30"))
        var online = DFlashRunCommand.OnlineCost(table: table, decodeMs: 14)
        // Nothing measured: the table, and no drafter time yet.
        #expect(online.passMs(rows: 1) == 14)
        #expect(online.passMs(rows: 4) == 30)
        // Four-row passes at 40 ms: 4 rows moves toward 40, and 2 rows (never
        // tried) by the same 4/3 the table was off.
        online.record(rows: 4, ms: 40)
        online.record(rows: 4, ms: 40)
        online.record(rows: 4, ms: 40)
        online.record(rows: 4, ms: 40)
        #expect(abs(online.scale - 40.0 / 30) < 1e-9)
        #expect(abs(online.stepMs(rows: 4) - 40) < 1e-9)
        #expect(abs(online.stepMs(rows: 2) - 20 * 40.0 / 30) < 1e-9)
        // Decode steps shrink toward --decode-ms; the drafter adds to every pass.
        online.record(rows: 1, ms: 18)
        #expect(abs(online.stepMs(rows: 1) - (14 * 4 + 18) / 5) < 1e-9)
        online.recordDraft(ms: 3)
        online.recordDraft(ms: 5)
        #expect(abs(online.passMs(rows: 4) - 44) < 1e-9)
        #expect(abs(online.passMs(rows: 1) - (4 + (14 * 4 + 18) / 5)) < 1e-9)
    }

    /// The classic rule: a full window of passes slower per token than a
    /// plain step pauses drafting; each losing window after a pause doubles
    /// the next pause, up to the cap; a winning window resets it. No decode
    /// time, no pause.
    @Test func stepsAsideWhileDraftingLoses() {
        typealias Aside = DFlashRunCommand.StepAside
        var aside = Aside(rule: .classic)
        func lose(_ passes: Int = Aside.window) {
            // 2 tokens in 30 ms: 15 ms a token against a 10 ms plain step.
            for _ in 0..<passes { aside.record(tokens: 2, ms: 30, decodeMs: 10) }
        }
        lose(Aside.window - 1)
        #expect(aside.remaining == 0, "a window not yet full decides nothing")
        lose(1)
        #expect(aside.remaining == Aside.firstPause)
        #expect(aside.pause == 2 * Aside.firstPause)
        var steps = 0
        while aside.takeStep() { steps += 1 }
        #expect(steps == Aside.firstPause)
        // The window starts afresh after a pause: one more losing pass decides
        // nothing; a full losing window pauses twice as long.
        lose(1)
        #expect(aside.remaining == 0)
        lose(Aside.window - 1)
        #expect(aside.remaining == 2 * Aside.firstPause)
        while aside.takeStep() {}
        // 4 tokens in 30 ms (7.5 a token) wins: no pause, and the next is short.
        for _ in 0..<Aside.window { aside.record(tokens: 4, ms: 30, decodeMs: 10) }
        #expect(aside.remaining == 0)
        #expect(aside.pause == Aside.firstPause)
        // Losing for good: the pause grows to the cap and stays there.
        for _ in 0..<12 {
            lose()
            while aside.takeStep() {}
        }
        #expect(aside.pause == Aside.maxPause)
        lose()
        #expect(aside.remaining == Aside.maxPause)
        // No decode time to compare against: never.
        var blind = Aside(rule: .classic)
        for _ in 0..<(3 * Aside.window) { blind.record(tokens: 1, ms: 100, decodeMs: 0) }
        #expect(blind.remaining == 0)
    }

    /// The early rule: a few passes far behind plain decode pause drafting
    /// without waiting for a full window, one a little behind still waits for
    /// it, and after a pause a short probe decides; a probe that wins goes
    /// back to drafting with the pause kept, until a full window wins.
    @Test func stepsAsideEarlyWhereDraftingLosesBadly() {
        typealias Aside = DFlashRunCommand.StepAside
        func record(_ aside: inout Aside, passes: Int, tokens: Int, ms: Double) {
            for _ in 0..<passes { aside.record(tokens: tokens, ms: ms, decodeMs: 10) }
        }
        // 2 tokens in 30 ms: each pass a plain step (10 ms) behind.
        var aside = Aside(rule: .early)
        record(&aside, passes: Aside.probe - 1, tokens: 2, ms: 30)
        #expect(aside.remaining == 0, "two steps behind is not past the margin")
        record(&aside, passes: 1, tokens: 2, ms: 30)
        #expect(aside.remaining == Aside.firstPause)
        #expect(aside.pause == 2 * Aside.firstPause)
        #expect(aside.probing)
        while aside.takeStep() {}
        // After the pause the probe decides on any loss at all.
        record(&aside, passes: Aside.probe - 1, tokens: 2, ms: 21)
        #expect(aside.remaining == 0)
        record(&aside, passes: 1, tokens: 2, ms: 21)
        #expect(aside.remaining == 2 * Aside.firstPause)
        #expect(aside.pause == 4 * Aside.firstPause)
        while aside.takeStep() {}
        // A winning probe (4 tokens in 30 ms) drafts on, the pause kept ...
        record(&aside, passes: Aside.probe, tokens: 4, ms: 30)
        #expect(aside.remaining == 0)
        #expect(!aside.probing)
        #expect(aside.pause == 4 * Aside.firstPause)
        // ... until a full window wins.
        record(&aside, passes: Aside.window - Aside.probe, tokens: 4, ms: 30)
        #expect(aside.remaining == 0)
        #expect(aside.pause == Aside.firstPause)

        // A pass 1 ms behind: only a full window decides.
        var mild = Aside(rule: .early)
        record(&mild, passes: Aside.window - 1, tokens: 2, ms: 21)
        #expect(mild.remaining == 0)
        record(&mild, passes: 1, tokens: 2, ms: 21)
        #expect(mild.remaining == Aside.firstPause)

        // No decode time to compare against: never.
        var blind = Aside(rule: .early)
        for _ in 0..<(3 * Aside.window) { blind.record(tokens: 1, ms: 100, decodeMs: 0) }
        #expect(blind.remaining == 0)
    }

    @Test func findsTheFirstDifference() {
        #expect(DFlashRunCommand.firstDifference([1, 2, 3], [1, 2, 3]) == nil)
        #expect(DFlashRunCommand.firstDifference([1, 2, 3], [1, 5, 3]) == 1)
        #expect(DFlashRunCommand.firstDifference([1, 2], [1, 2, 3]) == 2)
        #expect(DFlashRunCommand.firstDifference([], []) == nil)
    }

    /// FNV-1a 64 over each token's four little-endian bytes, order-sensitive.
    @Test func hashesThePlainTokens() {
        #expect(DFlashRunCommand.tokenHash([]) == 0xcbf2_9ce4_8422_2325)
        #expect(DFlashRunCommand.tokenHash([1]) == 0xad2a_ca77_4798_5764)
        #expect(DFlashRunCommand.tokenHash([1, 2]) == 0xc9c2_8939_c996_68c6)
        #expect(DFlashRunCommand.tokenHash([2, 1]) == 0x46c2_da3b_e7c3_1176)
        #expect(DFlashRunCommand.tokenHash([-1]) == 0x994f_7665_3e2a_3951)
    }
}
