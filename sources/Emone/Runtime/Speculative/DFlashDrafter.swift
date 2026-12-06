import Foundation
import Metal

/// Which skinny kernel a block's bf16 products run on (`EMONE_DFLASH_SKINNY`).
/// All but `ahead4` compute `dflash_gemm_bf16_skinny`'s bits; they differ in
/// when a step's input is read.
public enum DFlashSkinnyKernel: String, Sendable, CaseIterable {
    /// `dflash_gemm_bf16_skinny`, which reads and widens each X row's values
    /// in turn as it builds the step's fragments.
    case prod
    /// `dflash_skinny_variant` reading all of a step's X with its next
    /// weights before widening any (the default: 2.24 against 3.30 ms of
    /// block products a pass in the 856f0c1 bench).
    case grouped = "4x8"
    /// The same with X read a step ahead with the weights.
    case ahead = "4x8_xa"
    /// Four K slices a threadgroup (128 threads), X a step ahead: K is cut in
    /// four, so the rounding moves (drafts may; the output cannot).
    case ahead4 = "4x4_xa"

    /// The kernel's function in the speculative module.
    var function: String {
        self == .prod ? "dflash_gemm_bf16_skinny" : "dflash_skinny_\(rawValue)"
    }
    /// Its threads a threadgroup (32 output columns each).
    var threads: Int { self == .ahead4 ? 128 : 256 }

    /// `EMONE_DFLASH_SKINNY`, else `grouped`.
    public static let configured =
        Self(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_SKINNY"] ?? "")
        ?? .grouped
}

/// The DFlash block drafter on the GPU, the same computation as the CPU
/// reference (`DFlashDrafterCPU` in the CLI), with the checkpoint's bf16
/// weights and fp16 activations summed in fp32.
///
/// - Context: each committed position's target features (the residual after
///   `targetLayerIDs`, concatenated) through `fc` and `hidden_norm`, then
///   every layer's own `k_proj` (with `k_norm` and RoPE at the position) and
///   `v_proj`, kept in that layer's K/V cache. Only context is cached.
/// - A block: `[last committed token, mask x (block - 1)]` embedded with the
///   target's table at positions `contextCount ..< contextCount + block`. Its
///   K/V rows are written into the cache just past the context, where the next
///   context rows overwrite them, so attention reads one contiguous run of
///   keys. Sliding layers are causal with a window; full layers see the block.
/// - Output: the drafter's final norm, then the target's LM head on rows
///   `1 ... headRows`, and each row's top token with its probability.
///
/// Everything for one pass is encoded into one command buffer on the
/// target's queue, which runs it in order with the target's own work.
public final class DFlashDrafter {
    public let config: DFlashDrafterConfig
    public let maxContext: Int
    public private(set) var contextCount = 0

    private let runner: RealForwardRunner
    private let session: SpeculativeBlockSession
    private let kernels: SpeculativeKernels
    private let device: MTLDevice

    /// 4-bit affine weights `[n, k]` in the target's own format: eight values
    /// a little-endian word, low nibble first, and a bf16 scale and bias per
    /// 64 values along K of each row.
    struct Q4Weight {
        /// `[n, k / 8]` words.
        let packed: MTLBuffer
        /// `[n, k / 64]` bf16 bits each.
        let scales: MTLBuffer
        let biases: MTLBuffer
    }

    /// A projection's weight `[n, k]`: the checkpoint's bf16, which products
    /// of any height take, and under `WeightFormat.q4` a 4-bit copy made
    /// from it at load, which products of at most 16 rows take. A projection
    /// only a block multiplies keeps no bf16 once it has the copy.
    struct Projection {
        let bf16: MTLBuffer?
        let q4: Q4Weight?
    }

    private struct Layer {
        let inputNorm: MTLBuffer
        let postNorm: MTLBuffer
        let q: Projection
        let k: Projection
        let v: Projection
        let o: Projection
        let qNorm: MTLBuffer
        let kNorm: MTLBuffer
        let gate: Projection
        let up: Projection
        let down: Projection
        /// fp16 `[maxContext + block, kvHeads * headDim]`.
        let keys: MTLBuffer
        let values: MTLBuffer
    }

    private let layers: [Layer]
    private let fc: Projection
    private let hiddenNorm: MTLBuffer
    private let finalNorm: MTLBuffer

    /// Context rows one append may carry (a prefill span).
    private let rowCapacity: Int
    private let x: MTLBuffer
    private let normed: MTLBuffer
    private let q: MTLBuffer
    private let attended: MTLBuffer
    private let gateRows: MTLBuffer
    private let upRows: MTLBuffer
    private let actRows: MTLBuffer
    private let contextRows: MTLBuffer
    private let contextNormed: MTLBuffer
    private let maskRow: MTLBuffer
    private let tokenRow: MTLBuffer
    /// RoPE rows for a block and for a context span (separate, since one
    /// command buffer may hold both).
    private let blockRope: MTLBuffer
    private let contextRope: MTLBuffer
    private let blockLogits: MTLBuffer
    private let topIDs: MTLBuffer
    private let topProbs: MTLBuffer
    private let samplingVocab: Int
    /// fp32 split-K partial tiles, `[splits, rows, N]` for the largest plan.
    private let partials: MTLBuffer

    /// Split-K for products of at most 16 rows (`EMONE_DFLASH_SPLITK=0`
    /// turns it off): a block's projections cut K into ranges, one
    /// threadgroup each, so the GPU has enough threadgroups to keep its loads
    /// in flight. Moves rounding only (fp32 partials, summed in order).
    public internal(set) var splitK =
        ProcessInfo.processInfo.environment["EMONE_DFLASH_SPLITK"] != "0"
    /// The fewest 32-wide K steps a split may take (tests lower it to reach
    /// the split path on tiny widths; the partials are sized for 1).
    var splitKMinSteps = 4

    /// Products of at most 16 rows on `dflash_gemm_bf16_skinny`: W streamed
    /// into simdgroup fragments with no staging, eight K slices per
    /// threadgroup summed in order. `EMONE_DFLASH_GEMM=tiled` keeps the
    /// 16 x 64 tiled GEMM (with split-K). Moves rounding only.
    public internal(set) var skinny =
        ProcessInfo.processInfo.environment["EMONE_DFLASH_GEMM"] != "tiled"
    /// Output columns one `dflash_gemm_bf16_skinny` threadgroup owns, and
    /// its threads (eight simdgroups; `dflash_gemm_q4_skinny` the same).
    static let skinnyColumns = 32
    static let skinnyThreads = 256
    /// The bf16 skinny kernel the block products run on
    /// (`EMONE_DFLASH_SKINNY`).
    public var skinnyKernel: DFlashSkinnyKernel { kernels.skinny }

    /// `EMONE_DFLASH_CONCURRENT=1`: a block's layers, and a context append
    /// of at most 16 rows, on one concurrent compute encoder with a barrier
    /// only where a kernel reads what an earlier one wrote, so independent
    /// small products (q, k and v; gate and up; every layer's context k and
    /// v) share the GPU instead of each waiting for the last to drain. Runs
    /// on the skinny products only (split-K shares one scratch). Moves no
    /// values.
    public internal(set) var concurrent =
        ProcessInfo.processInfo.environment["EMONE_DFLASH_CONCURRENT"] == "1"

    /// A concurrent encoder for `rows` rows of products on `cb`, when
    /// `concurrent` holds and not timing phase by phase (`cb` nil); else nil,
    /// each kernel taking an encoder of its own.
    private func concurrentEncoder(
        _ cb: MTLCommandBuffer?, rows: Int
    ) throws -> MTLComputeCommandEncoder? {
        guard concurrent, skinny, rows <= 16, let cb else { return nil }
        guard let encoder = cb.timedComputeEncoder(dispatchType: .concurrent) else {
            throw MetalError.commandEncoderFailed
        }
        return encoder
    }

    /// How a block's attention is laid out on the GPU (`EMONE_DFLASH_ATTN`).
    /// A query's arithmetic is the same in each, up to how fast math contracts
    /// it (a value can move by an fp16 ulp).
    public enum AttentionLayout: String, Sendable, CaseIterable {
        /// One threadgroup per (query head, block row): each query head
        /// reads its K/V head's keys on its own.
        case head
        /// One threadgroup per (K/V head, block row) for every query head
        /// sharing that K/V head: each key read once for them all (the
        /// default; `head` when the heads don't group within its limits).
        case group
        /// The same with two block rows per threadgroup.
        case group2

        var rowsPerThreadgroup: Int { self == .group2 ? 2 : 1 }

        /// `EMONE_DFLASH_ATTN`, else `group`.
        static let configured =
            Self(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_ATTN"] ?? "") ?? .group
    }
    public internal(set) var attentionLayout = AttentionLayout.configured

    /// What the drafter's projections multiply with (`EMONE_DFLASH_WEIGHTS`).
    public enum WeightFormat: String, Sendable, CaseIterable {
        /// The checkpoint's bf16 (the default).
        case bf16
        /// 4-bit affine, group 64, made from the bf16 at load (the target's
        /// own format): a quarter of the bytes a pass reads. Drafts can
        /// differ from bf16's; the output cannot, since the target verifies
        /// every one.
        case q4

        /// `EMONE_DFLASH_WEIGHTS`, else `bf16`.
        public static let configured =
            Self(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_WEIGHTS"] ?? "")
            ?? .bf16
    }
    public let weightFormat: WeightFormat
    /// How many of the projections have a 4-bit copy (`fc` and seven a
    /// layer, where the kernel takes their shapes).
    public let quantizedProjections: Int

    /// How many vocabulary ids the draft head scores: ids `0 ..< headVocab`
    /// (`EMONE_DFLASH_HEAD_VOCAB`, rounded down to a multiple of 64, the
    /// vocabulary's size or more for the whole head; `defaultHeadVocab`
    /// otherwise). Byte-pair merges number the frequent tokens first, so a
    /// prefix of the head covers most of what the target emits for a
    /// fraction of the head's reads and arithmetic; a draft can never propose
    /// an id past it, so where the target emits one the verify rejects that
    /// draft. The output is the target's either way.
    public internal(set) var headVocab: Int

    /// The draft head's width unless set: half of Qwen 3.6's head. On the
    /// test prompts at most 1 token in 256 the target emitted lay past it
    /// (3 to 11 past 65536), and a busy M1 Max spent 8.4 of a pass's 15 ms
    /// in the whole head.
    static let defaultHeadVocab = 131_072

    /// `EMONE_DFLASH_HEAD_VOCAB` for a head of `vocab` ids: a multiple of 64
    /// below `vocab`, or `vocab` when asked for that many or more; unset or
    /// unreadable, `defaultHeadVocab` (or `vocab` when that is smaller).
    static func configuredHeadVocab(
        vocab: Int, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        guard let text = environment["EMONE_DFLASH_HEAD_VOCAB"], let asked = Int(text),
            asked >= 64
        else { return min(vocab, defaultHeadVocab) }
        return asked >= vocab ? vocab : asked / 64 * 64
    }

    /// `EMONE_DFLASH_SPLIT=1`: each phase of a pass (context, embed,
    /// attention projections, attention, output projection, MLP, head,
    /// top-1) on its own command buffer, waited on, its GPU time added to
    /// `phaseMillis`. For finding where a pass's time goes: the waits cost
    /// time of their own, so a split pass is slower than a plain one.
    public static let splitTiming = ProcessInfo.processInfo.environment["EMONE_DFLASH_SPLIT"] == "1"
    /// GPU milliseconds of the passes `appendAndDraft` ran whole (not under
    /// split timing), and how many: against the pass's wall time, what the
    /// host and the command buffer's round trip add.
    public private(set) var passGPUMillis = 0.0
    public private(set) var gpuTimedPasses = 0
    /// Host milliseconds those passes spent encoding, up to the last commit.
    public private(set) var passEncodeMillis = 0.0

    /// `EMONE_DFLASH_COMMIT_LAYERS=N` (N > 0): a pass is committed in pieces,
    /// after its context append and after every N block layers, each piece on
    /// a command buffer of its own, so the GPU starts while the host encodes
    /// the rest. 0 (the default) is one command buffer; `concurrent`, whose
    /// one encoder spans the layers, ignores it.
    public internal(set) var commitLayers =
        max(0, Int(ProcessInfo.processInfo.environment["EMONE_DFLASH_COMMIT_LAYERS"] ?? "") ?? 0)

    /// GPU milliseconds per phase over `timedPasses` split passes.
    public private(set) var phaseMillis: [String: Double] = [:]
    public private(set) var timedPasses = 0
    /// The phases in pass order, for reporting.
    public static let phases = [
        "context", "embed", "attn_proj", "attn", "o_proj", "mlp", "head", "top1",
    ]

    public enum Failure: Error, CustomStringConvertible {
        case shape(String)
        public var description: String {
            switch self {
            case .shape(let detail): "DFlash drafter: \(detail)"
            }
        }
    }

    /// Loads the drafter in `directory` for the target behind `session`,
    /// whose buffers (features) and kernels it shares. `samplingVocab` bounds
    /// the draft picks to ids the tokenizer can decode.
    public init(
        directory: URL, runner: RealForwardRunner, session: SpeculativeBlockSession,
        maxContext: Int, samplingVocab: Int, weights: WeightFormat = .configured
    ) throws {
        let config = try DFlashDrafterConfig.read(directory.appendingPathComponent("config.json"))
        self.config = config
        self.weightFormat = weights
        self.runner = runner
        self.session = session
        self.kernels = session.kernels
        self.maxContext = maxContext
        self.samplingVocab = min(samplingVocab, runner.cfg.vocabSize)
        self.headVocab = Self.configuredHeadVocab(vocab: runner.cfg.vocabSize)
        let device = runner.speculativeContext.device
        self.device = device
        guard config.hidden == runner.cfg.hiddenSize else {
            throw Failure.shape(
                "hidden \(config.hidden) is not the target's \(runner.cfg.hiddenSize)")
        }
        guard config.headDim == 128 else {
            throw Failure.shape("head width \(config.headDim); the kernels take 128")
        }
        guard config.heads % config.kvHeads == 0, config.blockSize >= 2 else {
            throw Failure.shape(
                "heads \(config.heads) over \(config.kvHeads), block \(config.blockSize)")
        }
        guard config.targetLayerIDs == session.featureLayers else {
            throw Failure.shape(
                "target layers \(config.targetLayerIDs), session \(session.featureLayers)")
        }
        let h = config.hidden
        let qDim = config.heads * config.headDim
        let kvDim = config.kvHeads * config.headDim
        let f = config.intermediate
        let featureWidth = h * config.targetLayerIDs.count
        // The linear kernel steps through its inputs 32 at a time.
        for (name, width) in [("hidden", h), ("intermediate", f), ("features", featureWidth)]
        where width % 32 != 0 {
            throw Failure.shape("\(name) width \(width) is not a multiple of 32")
        }

        let file = try SafeTensorsFile(url: directory.appendingPathComponent("model.safetensors"))
        let prefix = file.entries["model.fc.weight"] != nil ? "model." : ""
        func weight(_ name: String, _ count: Int) throws -> MTLBuffer {
            let entry = try file.entry(prefix + name)
            guard entry.count == count else {
                throw Failure.shape("\(name) has \(entry.count) values, expected \(count)")
            }
            guard
                let buffer = device.makeBuffer(
                    length: max(2, count * 2), options: .storageModeShared)
            else { throw MetalError.bufferAllocationFailed("dflash.\(name)") }
            buffer.label = "dflash.\(name)"
            if entry.dtype == "BF16" {
                let raw = try file.bytes(prefix + name)
                guard raw.count == count * 2, let base = raw.baseAddress else {
                    throw Failure.shape("\(name) holds \(raw.count) bytes")
                }
                buffer.contents().copyMemory(from: base, byteCount: count * 2)
            } else {
                // Round to nearest even, as torch's bf16 cast does.
                let values = try file.floats(prefix + name)
                let bits = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
                for i in 0..<count {
                    let u = values[i].bitPattern
                    bits[i] = UInt16((u &+ 0x7FFF &+ ((u >> 16) & 1)) >> 16)
                }
            }
            return buffer
        }
        func scratch(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard
                let made = device.makeBuffer(
                    length: max(16, bytes),
                    options: shared ? .storageModeShared : .storageModePrivate)
            else { throw MetalError.bufferAllocationFailed(label) }
            made.label = "dflash.\(label)"
            return made
        }
        /// `[n, k]`, with a 4-bit copy under `q4` where the kernel takes the
        /// shape; the bf16 kept only for products past 16 rows (`wide`).
        let q4Runs =
            session.kernels.gemmQ4Skinny.maxTotalThreadsPerThreadgroup >= Self.skinnyThreads
        func projection(_ name: String, n: Int, k: Int, wide: Bool) throws -> Projection {
            let bf16 = try weight(name, n * k)
            guard weights == .q4, q4Runs, Self.q4Accepts(n: n, k: k) else {
                return Projection(bf16: bf16, q4: nil)
            }
            let q4 = try Self.quantizeQ4(bf16, n: n, k: k, device: device, label: name)
            return Projection(bf16: wide ? bf16 : nil, q4: q4)
        }
        let half = MemoryLayout<Float16>.stride
        let cacheRows = maxContext + config.blockSize
        // `fc`, `k_proj` and `v_proj` also take a prefill span's context rows.
        fc = try projection("fc.weight", n: h, k: featureWidth, wide: true)
        hiddenNorm = try weight("hidden_norm.weight", h)
        finalNorm = try weight("norm.weight", h)
        layers = try (0..<config.layers).map { l in
            let p = "layers.\(l)."
            return Layer(
                inputNorm: try weight(p + "input_layernorm.weight", h),
                postNorm: try weight(p + "post_attention_layernorm.weight", h),
                q: try projection(p + "self_attn.q_proj.weight", n: qDim, k: h, wide: false),
                k: try projection(p + "self_attn.k_proj.weight", n: kvDim, k: h, wide: true),
                v: try projection(p + "self_attn.v_proj.weight", n: kvDim, k: h, wide: true),
                o: try projection(p + "self_attn.o_proj.weight", n: h, k: qDim, wide: false),
                qNorm: try weight(p + "self_attn.q_norm.weight", config.headDim),
                kNorm: try weight(p + "self_attn.k_norm.weight", config.headDim),
                gate: try projection(p + "mlp.gate_proj.weight", n: f, k: h, wide: false),
                up: try projection(p + "mlp.up_proj.weight", n: f, k: h, wide: false),
                down: try projection(p + "mlp.down_proj.weight", n: h, k: f, wide: false),
                keys: try scratch(cacheRows * kvDim * half, "keys\(l)"),
                values: try scratch(cacheRows * kvDim * half, "values\(l)"))
        }
        quantizedProjections =
            (fc.q4 == nil ? 0 : 1)
            + layers.reduce(0) { total, layer in
                total
                    + [layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down]
                    .filter { $0.q4 != nil }.count
            }
        // A block's rows run the layers; a span of context rows only runs
        // `fc`, `hidden_norm` and the K/V projections.
        let block = config.blockSize
        let rows = max(block, session.featureRowCapacity)
        rowCapacity = rows
        x = try scratch(block * h * half, "x")
        normed = try scratch(block * h * half, "normed")
        q = try scratch(block * qDim * half, "q")
        attended = try scratch(block * qDim * half, "attended")
        gateRows = try scratch(block * f * half, "gate")
        upRows = try scratch(block * f * half, "up")
        actRows = try scratch(block * f * half, "act")
        contextRows = try scratch(rows * h * half, "contextRows")
        contextNormed = try scratch(rows * h * half, "contextNormed")
        maskRow = try scratch(h * half, "maskRow")
        tokenRow = try scratch(h * half, "tokenRow")
        blockRope = try scratch(
            config.blockSize * config.headDim * 4, "blockRope", shared: true)
        contextRope = try scratch(rows * config.headDim * 4, "contextRope", shared: true)
        blockLogits = try scratch(
            config.blockSize * runner.cfg.vocabSize * half, "blockLogits")
        topIDs = try scratch(config.blockSize * 4, "topIDs", shared: true)
        topProbs = try scratch(config.blockSize * 4, "topProbs", shared: true)
        let shapes = [
            (h, featureWidth), (qDim, h), (kvDim, h), (h, qDim), (f, h), (h, f),
        ]
        var partialFloats = 0
        for (n, k) in shapes {
            let splits = Self.splitKPlan(n: n, k: k, m: 16, minSteps: 1).splits
            partialFloats = max(partialFloats, splits * 16 * n)
        }
        partials = try scratch(partialFloats * 4, "partials")

        // The grouped attention's pipeline is made now, not inside a pass.
        if let group = Self.attentionGroup(heads: config.heads, kvHeads: config.kvHeads),
            attentionLayout != .head
        {
            _ = try kernels.attentionGroup(group: group, rows: attentionLayout.rowsPerThreadgroup)
        }

        // The mask row never changes: embed it once.
        let queue = runner.speculativeContext.queue
        guard let cb = queue.makeCommandBuffer() else { throw MetalError.commandEncoderFailed }
        try runner.encodeRawTokenEmbedding(
            commandBuffer: cb, token: config.maskTokenID, out: maskRow)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        if let error = cb.error { throw ModelError.commandBufferFailed(detail: "\(error)") }
    }

    /// Forgets the context (a new sequence).
    public func reset() { contextCount = 0 }

    /// Keeps only the first `count` context positions (a sequence resumed
    /// at `count` on the same tokens); the next appends overwrite the rest.
    public func rewind(to count: Int) {
        precondition((0...contextCount).contains(count), "rewind past the context")
        contextCount = count
    }

    /// The most feature rows one context append takes.
    public var contextRowCapacity: Int { min(rowCapacity, session.featureRowCapacity) }

    // MARK: - Encoders

    /// Split-K plan for an `m`-row product: about 512 threadgroups, each at
    /// least `minSteps` 32-wide steps of K, or one split (no partials) when
    /// M is more than one 16-row tile or K is too short to cut.
    static func splitKPlan(n: Int, k: Int, m: Int, minSteps: Int) -> (splits: Int, kPerSplit: Int) {
        let steps = k / 32
        let tiles = (n + 63) / 64
        let wanted = min(steps / max(1, minSteps), (512 + tiles - 1) / tiles)
        guard m <= 16, wanted > 1 else { return (1, k) }
        let per = (steps + wanted - 1) / wanted
        return ((steps + per - 1) / per, per * 32)
    }

    /// `y = x * weight^T (+ y)`: a product of at most 16 rows on the 4-bit
    /// copy where the projection has one, else on its bf16.
    private func encodeGEMM(
        _ cb: MTLCommandBuffer, weight projection: Projection, x: MTLBuffer, xOffset: Int = 0,
        xStride: Int, y: MTLBuffer, yOffset: Int = 0, yStride: Int,
        n: Int, k: Int, m: Int, addResidual: Bool = false,
        on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        if let q4 = projection.q4, m <= 16, xStride % 8 == 0, xOffset % 16 == 0 {
            try Self.encodeQ4SkinnyGEMM(
                cb, kernels: kernels, weight: q4, x: x, xOffset: xOffset, xStride: xStride,
                y: y, yOffset: yOffset, yStride: yStride, n: n, k: k, m: m,
                addResidual: addResidual, on: shared)
            return
        }
        guard let weight = projection.bf16 else {
            throw Failure.shape("a \(m)-row product of \(n) x \(k) has no bf16 weights")
        }
        if skinny, m <= 16, n % Self.skinnyColumns == 0, k % 32 == 0, xStride % 8 == 0,
            xOffset % 16 == 0,
            kernels.gemmSkinny.maxTotalThreadsPerThreadgroup >= kernels.skinny.threads
        {
            try Self.encodeSkinnyGEMM(
                cb, kernels: kernels, weight: weight, x: x, xOffset: xOffset, xStride: xStride,
                y: y, yOffset: yOffset, yStride: yStride, n: n, k: k, m: m,
                addResidual: addResidual, on: shared)
            return
        }
        let plan =
            splitK
            ? Self.splitKPlan(n: n, k: k, m: m, minSteps: splitKMinSteps)
            : (splits: 1, kPerSplit: k)
        if plan.splits > 1 {
            // Its partials are one scratch: never two at once.
            guard shared == nil else {
                throw Failure.shape("a split-K product on a concurrent encoder")
            }
            try encodeSplitGEMM(
                cb, weight: weight, x: x, xOffset: xOffset, xStride: xStride, y: y,
                yOffset: yOffset, yStride: yStride, n: n, k: k, m: m,
                addResidual: addResidual, splits: plan.splits, kPerSplit: plan.kPerSplit)
            return
        }
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.gemm)
        encoder.setBuffer(weight, offset: 0, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBuffer(y, offset: yOffset, index: 3)
        var p = (
            UInt32(n), UInt32(k), UInt32(m), UInt32(xStride), UInt32(yStride),
            UInt32(addResidual ? 1 : 0)
        )
        encoder.setBytes(&p.0, length: 4, index: 4)
        encoder.setBytes(&p.1, length: 4, index: 5)
        encoder.setBytes(&p.2, length: 4, index: 6)
        encoder.setBytes(&p.3, length: 4, index: 7)
        encoder.setBytes(&p.4, length: 4, index: 8)
        encoder.setBytes(&p.5, length: 4, index: 9)
        // 16 x 64 tiles of Y, four simdgroups each.
        encoder.dispatchThreadgroups(
            MTLSize(width: (n + 63) / 64, height: (m + 15) / 16, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    /// A block's product (M <= 16) on `dflash_gemm_bf16_skinny`: one
    /// threadgroup per 32 output columns. Y may be the residual (in place).
    static func encodeSkinnyGEMM(
        _ cb: MTLCommandBuffer, kernels: SpeculativeKernels, weight: MTLBuffer, x: MTLBuffer,
        xOffset: Int, xStride: Int, y: MTLBuffer, yOffset: Int, yStride: Int,
        n: Int, k: Int, m: Int, addResidual: Bool, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.gemmSkinny)
        encoder.setBuffer(weight, offset: 0, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBuffer(y, offset: yOffset, index: 3)
        var p = (
            UInt32(n), UInt32(k), UInt32(m), UInt32(xStride), UInt32(yStride),
            UInt32(addResidual ? 1 : 0)
        )
        encoder.setBytes(&p.0, length: 4, index: 4)
        encoder.setBytes(&p.1, length: 4, index: 5)
        encoder.setBytes(&p.2, length: 4, index: 6)
        encoder.setBytes(&p.3, length: 4, index: 7)
        encoder.setBytes(&p.4, length: 4, index: 8)
        encoder.setBytes(&p.5, length: 4, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: n / Self.skinnyColumns, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: kernels.skinny.threads, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    /// Whether `dflash_gemm_q4_skinny` takes a `[n, k]` weight.
    static func q4Accepts(n: Int, k: Int) -> Bool {
        Quantization.groupSize == 64 && n > 0 && n % skinnyColumns == 0 && k > 0 && k % 64 == 0
    }

    /// A block's product (M <= 16) on `dflash_gemm_q4_skinny`: one
    /// threadgroup per 32 output columns. Y may be the residual (in place).
    static func encodeQ4SkinnyGEMM(
        _ cb: MTLCommandBuffer, kernels: SpeculativeKernels, weight: Q4Weight, x: MTLBuffer,
        xOffset: Int, xStride: Int, y: MTLBuffer, yOffset: Int, yStride: Int,
        n: Int, k: Int, m: Int, addResidual: Bool, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        precondition(q4Accepts(n: n, k: k) && (1...16).contains(m), "q4 product \(m) x \(n) x \(k)")
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.gemmQ4Skinny)
        encoder.setBuffer(weight.packed, offset: 0, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBuffer(y, offset: yOffset, index: 3)
        var p = (
            UInt32(n), UInt32(k), UInt32(m), UInt32(xStride), UInt32(yStride),
            UInt32(addResidual ? 1 : 0)
        )
        encoder.setBytes(&p.0, length: 4, index: 4)
        encoder.setBytes(&p.1, length: 4, index: 5)
        encoder.setBytes(&p.2, length: 4, index: 6)
        encoder.setBytes(&p.3, length: 4, index: 7)
        encoder.setBytes(&p.4, length: 4, index: 8)
        encoder.setBytes(&p.5, length: 4, index: 9)
        encoder.setBuffer(weight.scales, offset: 0, index: 10)
        encoder.setBuffer(weight.biases, offset: 0, index: 11)
        encoder.dispatchThreadgroups(
            MTLSize(width: n / Self.skinnyColumns, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.skinnyThreads, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    /// `[n, k]` bf16 weights (`bf16`, shared) as 4-bit affine, each row as
    /// `Quantization.quantizeInt4Affine` makes one: per group of 64, scale
    /// `(max - min) / 15` (1 for a constant group) and bias `min`, both
    /// rounded to bf16, then `q = round((w - bias) / scale)` in `0 ... 15`.
    static func quantizeQ4(
        _ bf16: MTLBuffer, n: Int, k: Int, device: MTLDevice, label: String
    ) throws -> Q4Weight {
        precondition(q4Accepts(n: n, k: k) && bf16.length >= n * k * 2)
        let groups = k / Quantization.groupSize
        func shared(_ bytes: Int, _ suffix: String) throws -> MTLBuffer {
            guard let made = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw MetalError.bufferAllocationFailed("dflash.\(label).\(suffix)")
            }
            made.label = "dflash.\(label).\(suffix)"
            return made
        }
        let packed = try shared(n * k / 2, "q4")
        let scales = try shared(n * groups * 2, "scales")
        let biases = try shared(n * groups * 2, "biases")
        quantizeQ4(
            bits: UnsafePointer(bf16.contents().bindMemory(to: UInt16.self, capacity: n * k)),
            n: n, k: k,
            packed: packed.contents().bindMemory(to: UInt32.self, capacity: n * k / 8),
            scales: scales.contents().bindMemory(to: UInt16.self, capacity: n * groups),
            biases: biases.contents().bindMemory(to: UInt16.self, capacity: n * groups))
        return Q4Weight(packed: packed, scales: scales, biases: biases)
    }

    /// The quantizer on raw memory: `bits` `[n, k]` bf16 into `packed`
    /// `[n, k / 8]` and `scales` / `biases` `[n, k / 64]`, rows in parallel.
    static func quantizeQ4(
        bits: UnsafePointer<UInt16>, n: Int, k: Int, packed: UnsafeMutablePointer<UInt32>,
        scales: UnsafeMutablePointer<UInt16>, biases: UnsafeMutablePointer<UInt16>
    ) {
        let group = Quantization.groupSize
        let groups = k / group
        let rowsPerTask = 32
        // `concurrentPerform` returns only after every iteration has finished,
        // so the buffers outlive the closure; Swift cannot see that through
        // the call and unsafe pointers are not `Sendable`, which is what these
        // bindings record. Each task writes its own rows only.
        nonisolated(unsafe) let bits = bits
        nonisolated(unsafe) let packed = packed
        nonisolated(unsafe) let scales = scales
        nonisolated(unsafe) let biases = biases
        DispatchQueue.concurrentPerform(iterations: (n + rowsPerTask - 1) / rowsPerTask) { task in
            for row in (task * rowsPerTask)..<min(n, (task + 1) * rowsPerTask) {
                for g in 0..<groups {
                    let values = bits + row * k + g * group
                    var low = Float.infinity
                    var high = -Float.infinity
                    for i in 0..<group {
                        let w = Quantization.bf16ToFloat(values[i])
                        if w < low { low = w }
                        if w > high { high = w }
                    }
                    let scaleBits = Quantization.bf16Bits(high == low ? 1 : (high - low) / 15.0)
                    let biasBits = Quantization.bf16Bits(low)
                    scales[row * groups + g] = scaleBits
                    biases[row * groups + g] = biasBits
                    let scale = Quantization.bf16ToFloat(scaleBits)
                    let bias = Quantization.bf16ToFloat(biasBits)
                    let inverse = scale == 0 ? Float(0) : 1.0 / scale
                    for word in 0..<(group / 8) {
                        var packedWord: UInt32 = 0
                        for j in 0..<8 {
                            let w = Quantization.bf16ToFloat(values[word * 8 + j])
                            let q = max(0, min(15, Int(((w - bias) * inverse).rounded())))
                            packedWord |= UInt32(q) << (4 * j)
                        }
                        packed[(row * k + g * group) / 8 + word] = packedWord
                    }
                }
            }
        }
    }

    /// The split-K product: partial tiles per K range, then their in-order
    /// sum (and the residual) into Y.
    private func encodeSplitGEMM(
        _ cb: MTLCommandBuffer, weight: MTLBuffer, x: MTLBuffer, xOffset: Int, xStride: Int,
        y: MTLBuffer, yOffset: Int, yStride: Int, n: Int, k: Int, m: Int,
        addResidual: Bool, splits: Int, kPerSplit: Int
    ) throws {
        guard splits * m * n * 4 <= partials.length else {
            throw Failure.shape("split-K partials \(splits) x \(m) x \(n) exceed the scratch")
        }
        guard let encoder = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        encoder.setComputePipelineState(kernels.gemmSplitK)
        encoder.setBuffer(weight, offset: 0, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(partials, offset: 0, index: 2)
        var p = (UInt32(n), UInt32(k), UInt32(m), UInt32(xStride), UInt32(kPerSplit))
        encoder.setBytes(&p.0, length: 4, index: 4)
        encoder.setBytes(&p.1, length: 4, index: 5)
        encoder.setBytes(&p.2, length: 4, index: 6)
        encoder.setBytes(&p.3, length: 4, index: 7)
        encoder.setBytes(&p.4, length: 4, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (n + 63) / 64, height: (m + 15) / 16, depth: splits),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.releaseEncoder()

        guard let reduce = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        reduce.setComputePipelineState(kernels.splitKReduce)
        reduce.setBuffer(partials, offset: 0, index: 0)
        reduce.setBuffer(y, offset: yOffset, index: 1)
        reduce.setBuffer(y, offset: yOffset, index: 2)
        var r = (UInt32(n), UInt32(m), UInt32(yStride), UInt32(splits), UInt32(addResidual ? 1 : 0))
        reduce.setBytes(&r.0, length: 4, index: 3)
        reduce.setBytes(&r.1, length: 4, index: 4)
        reduce.setBytes(&r.2, length: 4, index: 5)
        reduce.setBytes(&r.3, length: 4, index: 6)
        reduce.setBytes(&r.4, length: 4, index: 7)
        reduce.dispatchThreadgroups(
            MTLSize(width: (n + 63) / 64, height: m, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        reduce.releaseEncoder()
    }

    private func encodeNorm(
        _ cb: MTLCommandBuffer, x: MTLBuffer, xOffset: Int = 0, weight: MTLBuffer,
        y: MTLBuffer, rows: Int, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.rmsNorm)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(weight, offset: 0, index: 1)
        encoder.setBuffer(y, offset: 0, index: 2)
        var d = UInt32(config.hidden)
        var eps = config.eps
        encoder.setBytes(&d, length: 4, index: 3)
        encoder.setBytes(&d, length: 4, index: 4)
        encoder.setBytes(&d, length: 4, index: 5)
        encoder.setBytes(&eps, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    private func encodeHeadNormRope(
        _ cb: MTLCommandBuffer, x: MTLBuffer, xOffset: Int, rowStride: Int, heads: Int,
        weight: MTLBuffer, rope: MTLBuffer, rows: Int, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.headNormRope)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(weight, offset: 0, index: 1)
        encoder.setBuffer(rope, offset: 0, index: 2)
        var p = (UInt32(heads), UInt32(rowStride))
        var eps = config.eps
        encoder.setBytes(&p.0, length: 4, index: 3)
        encoder.setBytes(&p.1, length: 4, index: 4)
        encoder.setBytes(&eps, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    private func writeRope(_ buffer: MTLBuffer, start: Int, count: Int) {
        let rows = config.ropeRows(start: start, count: count)
        let out = buffer.contents().bindMemory(to: Float.self, capacity: rows.count)
        for (i, value) in rows.enumerated() { out[i] = value }
    }

    /// Runs `body` on `cb`; under split timing (`cb` nil) on a command buffer
    /// of its own, waited on, with its GPU time added to phase `name`.
    private func phase(
        _ name: String, _ cb: MTLCommandBuffer?, _ body: (MTLCommandBuffer) throws -> Void
    ) throws {
        if let cb {
            try body(cb)
            return
        }
        guard let own = runner.speculativeContext.queue.makeCommandBuffer() else {
            throw MetalError.commandEncoderFailed
        }
        own.label = "dflash.\(name)"
        try body(own)
        own.commitEncoded()
        own.waitUntilCompleted()
        if let error = own.error { throw ModelError.commandBufferFailed(detail: "\(error)") }
        phaseMillis[name, default: 0] += max(0, own.gpuEndTime - own.gpuStartTime) * 1000
    }

    /// Appends context for the next `rows` positions from the session's
    /// feature rows `0 ..< rows`, on `cb`.
    public func encodeAppendContext(_ cb: MTLCommandBuffer, rows: Int) throws {
        try appendContext(cb, rows: rows)
    }

    private func appendContext(_ cb: MTLCommandBuffer?, rows: Int) throws {
        guard rows > 0 else { return }
        guard rows <= rowCapacity, rows <= session.featureRowCapacity else {
            throw Failure.shape("\(rows) context rows exceed \(rowCapacity)")
        }
        guard contextCount + rows <= maxContext else {
            throw Failure.shape("context \(contextCount + rows) exceeds \(maxContext)")
        }
        let h = config.hidden
        let kvDim = config.kvHeads * config.headDim
        let half = MemoryLayout<Float16>.stride
        writeRope(contextRope, start: contextCount, count: rows)
        let at = contextCount * kvDim * half
        let shared = try concurrentEncoder(cb, rows: rows)
        defer { shared?.endEncoding() }
        let barrier: () -> Void = { shared?.memoryBarrier(scope: .buffers) }
        try phase("context", cb) { cb in
            try encodeGEMM(
                cb, weight: fc, x: session.features, xStride: session.featureWidth,
                y: contextRows, yStride: h, n: h, k: session.featureWidth, m: rows, on: shared)
            barrier()
            try encodeNorm(
                cb, x: contextRows, weight: hiddenNorm, y: contextNormed, rows: rows, on: shared)
            barrier()
            // Every layer's K and V products read the same normed rows: on a
            // concurrent encoder they all run at once, then their norms.
            for layer in layers {
                try encodeGEMM(
                    cb, weight: layer.k, x: contextNormed, xStride: h,
                    y: layer.keys, yOffset: at, yStride: kvDim, n: kvDim, k: h, m: rows,
                    on: shared)
                if shared == nil {
                    try encodeHeadNormRope(
                        cb, x: layer.keys, xOffset: at, rowStride: kvDim, heads: config.kvHeads,
                        weight: layer.kNorm, rope: contextRope, rows: rows)
                }
                try encodeGEMM(
                    cb, weight: layer.v, x: contextNormed, xStride: h,
                    y: layer.values, yOffset: at, yStride: kvDim, n: kvDim, k: h, m: rows,
                    on: shared)
            }
            guard shared != nil else { return }
            barrier()
            for layer in layers {
                try encodeHeadNormRope(
                    cb, x: layer.keys, xOffset: at, rowStride: kvDim, heads: config.kvHeads,
                    weight: layer.kNorm, rope: contextRope, rows: rows, on: shared)
            }
        }
        contextCount += rows
    }

    /// Drafts one block after `lastToken` (the newest committed token, at
    /// position `contextCount`), running the head on rows `1 ... headRows`.
    /// Read the picks with `readDraft(headRows:)` once `cb` has completed.
    public func encodeDraft(_ cb: MTLCommandBuffer, lastToken: Int32, headRows: Int) throws {
        try draft(cb, lastToken: lastToken, headRows: headRows)
    }

    private func draft(
        _ cb: MTLCommandBuffer?, lastToken: Int32, headRows: Int, pieces: PassPieces? = nil
    ) throws {
        let block = config.blockSize
        guard (1..<block).contains(headRows) else {
            throw Failure.shape("head rows \(headRows) outside 1 ..< \(block)")
        }
        guard contextCount + block <= maxContext + block else {
            throw Failure.shape("block past the context buffer")
        }
        let h = config.hidden
        let kvDim = config.kvHeads * config.headDim
        let half = MemoryLayout<Float16>.stride
        let rowBytes = h * half

        try phase("embed", cb) { cb in
            try runner.encodeRawTokenEmbedding(commandBuffer: cb, token: lastToken, out: tokenRow)
            guard let blit = cb.blitEncoder() else { throw MetalError.commandEncoderFailed }
            blit.copy(from: tokenRow, sourceOffset: 0, to: x, destinationOffset: 0, size: rowBytes)
            for row in 1..<block {
                blit.copy(
                    from: maskRow, sourceOffset: 0, to: x, destinationOffset: row * rowBytes,
                    size: rowBytes)
            }
            blit.endEncoding()
        }
        writeRope(blockRope, start: contextCount, count: block)
        let last = try encodeBlockLayers(cb, at: contextCount * kvDim * half, pieces: pieces)
        // Rows 1 ... headRows: final norm, the target's head, top token.
        try phase("head", last) { cb in
            try encodeNorm(
                cb, x: x, xOffset: rowBytes, weight: finalNorm, y: normed, rows: headRows)
            try runner.encodeLMHeadRows(
                commandBuffer: cb, x: normed, rows: headRows, logits: blockLogits,
                vocab: headVocab)
        }
        try phase("top1", last) { cb in
            guard let encoder = cb.timedComputeEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            encoder.setComputePipelineState(kernels.top1)
            encoder.setBuffer(blockLogits, offset: 0, index: 0)
            encoder.setBuffer(topIDs, offset: 0, index: 1)
            encoder.setBuffer(topProbs, offset: 0, index: 2)
            // Rows of `headVocab` logits; picks among the decodable ids.
            var p = (UInt32(min(samplingVocab, headVocab)), UInt32(headVocab))
            encoder.setBytes(&p.0, length: 4, index: 3)
            encoder.setBytes(&p.1, length: 4, index: 4)
            let threads = min(1024, kernels.top1.maxTotalThreadsPerThreadgroup) / 32 * 32
            encoder.dispatchThreadgroups(
                MTLSize(width: headRows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            encoder.releaseEncoder()
        }
    }

    /// A block's layers on `x`, its K/V rows at byte offset `at` of each
    /// layer's cache: on one concurrent encoder with barriers between the
    /// stages that depend on each other (`concurrent`), else one encoder a
    /// kernel. With `pieces`, a new command buffer every `commitLayers`
    /// layers; returns the one the layers ended on.
    private func encodeBlockLayers(
        _ first: MTLCommandBuffer?, at: Int, pieces: PassPieces? = nil
    ) throws -> MTLCommandBuffer? {
        var cb = first
        let block = config.blockSize
        let h = config.hidden
        let qDim = config.heads * config.headDim
        let kvDim = config.kvHeads * config.headDim
        let f = config.intermediate
        let shared = try concurrentEncoder(cb, rows: block)
        defer { shared?.endEncoding() }
        let barrier: () -> Void = { shared?.memoryBarrier(scope: .buffers) }
        for (l, layer) in layers.enumerated() {
            if let pieces, shared == nil, commitLayers > 0, l > 0, l % commitLayers == 0 {
                cb = try pieces.cut()
            }
            try phase("attn_proj", cb) { cb in
                try encodeNorm(
                    cb, x: x, weight: layer.inputNorm, y: normed, rows: block, on: shared)
                barrier()
                try encodeGEMM(
                    cb, weight: layer.q, x: normed, xStride: h, y: q, yStride: qDim,
                    n: qDim, k: h, m: block, on: shared)
                try encodeGEMM(
                    cb, weight: layer.k, x: normed, xStride: h,
                    y: layer.keys, yOffset: at, yStride: kvDim, n: kvDim, k: h, m: block,
                    on: shared)
                try encodeGEMM(
                    cb, weight: layer.v, x: normed, xStride: h,
                    y: layer.values, yOffset: at, yStride: kvDim, n: kvDim, k: h, m: block,
                    on: shared)
                barrier()
                try encodeHeadNormRope(
                    cb, x: q, xOffset: 0, rowStride: qDim, heads: config.heads,
                    weight: layer.qNorm, rope: blockRope, rows: block, on: shared)
                try encodeHeadNormRope(
                    cb, x: layer.keys, xOffset: at, rowStride: kvDim, heads: config.kvHeads,
                    weight: layer.kNorm, rope: blockRope, rows: block, on: shared)
                barrier()
            }
            try phase("attn", cb) { cb in
                try encodeAttention(cb, layer: l, rows: block, on: shared)
                barrier()
            }
            try phase("o_proj", cb) { cb in
                try encodeGEMM(
                    cb, weight: layer.o, x: attended, xStride: qDim, y: x, yStride: h,
                    n: h, k: qDim, m: block, addResidual: true, on: shared)
                barrier()
            }
            try phase("mlp", cb) { cb in
                try encodeNorm(cb, x: x, weight: layer.postNorm, y: normed, rows: block, on: shared)
                barrier()
                try encodeGEMM(
                    cb, weight: layer.gate, x: normed, xStride: h, y: gateRows, yStride: f,
                    n: f, k: h, m: block, on: shared)
                try encodeGEMM(
                    cb, weight: layer.up, x: normed, xStride: h, y: upRows, yStride: f,
                    n: f, k: h, m: block, on: shared)
                barrier()
                try encodeSwiGLU(cb, count: block * f, on: shared)
                barrier()
                try encodeGEMM(
                    cb, weight: layer.down, x: actRows, xStride: f, y: x, yStride: h,
                    n: h, k: f, m: block, addResidual: true, on: shared)
                barrier()
            }
        }
        return cb
    }

    /// The last draft's picks for rows `1 ... headRows`, after its command
    /// buffer completed.
    public func readDraft(headRows: Int) -> [(id: Int32, prob: Float)] {
        let ids = topIDs.contents().bindMemory(to: UInt32.self, capacity: headRows)
        let probs = topProbs.contents().bindMemory(to: Float.self, capacity: headRows)
        return (0..<headRows).map { (Int32(bitPattern: ids[$0]), probs[$0]) }
    }

    private func encodeAttention(
        _ cb: MTLCommandBuffer, layer l: Int, rows: Int, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        try Self.encodeBlockAttention(
            cb, kernels: kernels, layout: attentionLayout, q: q, keys: layers[l].keys,
            values: layers[l].values, out: attended, heads: config.heads, kvHeads: config.kvHeads,
            context: contextCount, rows: rows, causal: config.causal[l],
            window: config.window[l] ?? 0, scale: 1 / Float(config.headDim).squareRoot(),
            on: shared)
    }

    /// Query heads per K/V head when `dflash_block_attention_group` can take
    /// them, else nil.
    static func attentionGroup(heads: Int, kvHeads: Int) -> Int? {
        guard kvHeads > 0, heads % kvHeads == 0 else { return nil }
        let group = heads / kvHeads
        return group <= SpeculativeKernels.attentionGroupMax ? group : nil
    }

    /// Block attention of `rows` queries (positions `context ...`) over keys
    /// `0 ..< context + rows` of one layer's cache, head width 128, laid out
    /// as `layout` says (`head` when the heads don't group, or the grouped
    /// pipeline can't run 256 threads).
    static func encodeBlockAttention(
        _ cb: MTLCommandBuffer, kernels: SpeculativeKernels, layout: AttentionLayout, q: MTLBuffer,
        keys: MTLBuffer, values: MTLBuffer, out: MTLBuffer, heads: Int, kvHeads: Int, context: Int,
        rows: Int, causal: Bool, window: Int, scale: Float,
        on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        var pipeline = kernels.attention
        var grid = MTLSize(width: heads, height: rows, depth: 1)
        if layout != .head, let group = attentionGroup(heads: heads, kvHeads: kvHeads) {
            let perGroup = layout.rowsPerThreadgroup
            let grouped = try kernels.attentionGroup(group: group, rows: perGroup)
            if grouped.maxTotalThreadsPerThreadgroup >= 256 {
                pipeline = grouped
                grid = MTLSize(width: kvHeads, height: (rows + perGroup - 1) / perGroup, depth: 1)
            }
        }
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(keys, offset: 0, index: 1)
        encoder.setBuffer(values, offset: 0, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        var p = (
            UInt32(heads), UInt32(kvHeads), UInt32(context), UInt32(rows), UInt32(causal ? 1 : 0),
            UInt32(window)
        )
        var scale = scale
        encoder.setBytes(&p.0, length: 4, index: 4)
        encoder.setBytes(&p.1, length: 4, index: 5)
        encoder.setBytes(&p.2, length: 4, index: 6)
        encoder.setBytes(&p.3, length: 4, index: 7)
        encoder.setBytes(&p.4, length: 4, index: 8)
        encoder.setBytes(&p.5, length: 4, index: 9)
        encoder.setBytes(&scale, length: 4, index: 10)
        encoder.dispatchThreadgroups(
            grid, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    private func encodeSwiGLU(
        _ cb: MTLCommandBuffer, count: Int, on shared: MTLComputeCommandEncoder? = nil
    ) throws {
        guard let encoder = shared ?? cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(kernels.swiglu)
        encoder.setBuffer(gateRows, offset: 0, index: 0)
        encoder.setBuffer(upRows, offset: 0, index: 1)
        encoder.setBuffer(actRows, offset: 0, index: 2)
        var n = UInt32(count)
        encoder.setBytes(&n, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if shared == nil { encoder.releaseEncoder() }
    }

    // MARK: - Host conveniences (tests, tools)

    /// Appends `rows` feature rows already in the session's buffer, waiting.
    public func appendContext(rows: Int) throws {
        try run { try encodeAppendContext($0, rows: rows) }
    }

    /// Drafts and waits; returns rows `1 ... headRows`' picks.
    public func draft(lastToken: Int32, headRows: Int) throws -> [(id: Int32, prob: Float)] {
        try run { try encodeDraft($0, lastToken: lastToken, headRows: headRows) }
        return readDraft(headRows: headRows)
    }

    /// One speculative pass's drafting: appends the `contextRows` feature rows
    /// the last pass kept, then drafts after `lastToken`, in one command
    /// buffer, waiting once (or phase by phase under split timing).
    public func appendAndDraft(
        contextRows: Int, lastToken: Int32, headRows: Int
    ) throws -> [(id: Int32, prob: Float)] {
        if Self.splitTiming {
            try appendContext(nil, rows: contextRows)
            try draft(nil, lastToken: lastToken, headRows: headRows)
            timedPasses += 1
        } else {
            let started = DispatchTime.now().uptimeNanoseconds
            let pieces = try PassPieces(queue: runner.speculativeContext.queue)
            let cut = commitLayers > 0 && !concurrent
            try appendContext(pieces.current, rows: contextRows)
            if cut, contextRows > 0 { _ = try pieces.cut() }
            try draft(
                pieces.current, lastToken: lastToken, headRows: headRows,
                pieces: cut ? pieces : nil)
            passEncodeMillis += Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
            passGPUMillis += try pieces.finish()
            gpuTimedPasses += 1
        }
        return readDraft(headRows: headRows)
    }

    /// Forgets the split timings and the passes' GPU and encoding time.
    public func resetPhaseTimes() {
        phaseMillis = [:]
        timedPasses = 0
        passGPUMillis = 0
        gpuTimedPasses = 0
        passEncodeMillis = 0
    }

    /// The last draft's final-normed rows `1 ... rows` (what the head read),
    /// widened to Float: for comparing against the CPU reference.
    func readFinalRows(_ rows: Int) throws -> [[Float]] {
        let h = config.hidden
        let bytes = rows * h * MemoryLayout<Float16>.stride
        guard let shared = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("dflash.readFinalRows")
        }
        try run { cb in
            guard let blit = cb.blitEncoder() else { throw MetalError.commandEncoderFailed }
            blit.copy(from: normed, sourceOffset: 0, to: shared, destinationOffset: 0, size: bytes)
            blit.endEncoding()
        }
        let base = shared.contents().bindMemory(to: Float16.self, capacity: rows * h)
        return (0..<rows).map { r in (0..<h).map { Float(base[r * h + $0]) } }
    }

    /// Runs `body`'s command buffer and waits; returns its GPU milliseconds.
    @discardableResult
    private func run(_ body: (MTLCommandBuffer) throws -> Void) throws -> Double {
        guard let cb = runner.speculativeContext.queue.makeCommandBuffer() else {
            throw MetalError.commandEncoderFailed
        }
        cb.label = "dflash.drafter"
        try body(cb)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        if let error = cb.error { throw ModelError.commandBufferFailed(detail: "\(error)") }
        return max(0, cb.gpuEndTime - cb.gpuStartTime) * 1000
    }
}

/// A drafter pass's command buffers on one queue: the one being encoded, and
/// those committed before it (`EMONE_DFLASH_COMMIT_LAYERS`). The queue runs
/// them in order, so waiting on the last waits on all.
final class PassPieces {
    private let queue: MTLCommandQueue
    private(set) var current: MTLCommandBuffer
    private var all: [MTLCommandBuffer]

    init(queue: MTLCommandQueue) throws {
        self.queue = queue
        current = try Self.make(queue)
        all = [current]
    }

    private static func make(_ queue: MTLCommandQueue) throws -> MTLCommandBuffer {
        guard let cb = queue.makeCommandBuffer() else { throw MetalError.commandEncoderFailed }
        cb.label = "dflash.drafter"
        return cb
    }

    /// Commits the piece in hand and starts the next.
    func cut() throws -> MTLCommandBuffer {
        current.commitEncoded()
        current = try Self.make(queue)
        all.append(current)
        return current
    }

    /// Commits the last piece, waits for it, and returns the pieces' GPU
    /// milliseconds summed.
    func finish() throws -> Double {
        current.commitEncoded()
        current.waitUntilCompleted()
        var millis = 0.0
        for cb in all {
            if let error = cb.error { throw ModelError.commandBufferFailed(detail: "\(error)") }
            millis += max(0, cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
        return millis
    }
}
