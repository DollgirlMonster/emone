import Foundation
import Metal

/// The target side of a block speculative loop (DFlash): verify a block of
/// tokens with decode's arithmetic, pick each row's next token with decode's
/// own greedy sampler, keep any prefix of the block and roll the rest back,
/// and hand the drafter the target's features for every kept position.
///
/// A pass of R rows `[t0, d1 ... d(R-1)]` at position p runs one prefill
/// chunk on the verify-rows kernels (`EMONE_VERIFY_ROWS=1`), whose every row
/// is the bits a decode step computes for that token. Each Gated-DeltaNet
/// layer also writes its state and conv tail after rows 0 ... R-2 to the
/// block checkpoints, so keeping rows 0 ... a is one blit of checkpoint a back
/// into the live state plus a KV cursor rewind to p + a + 1; KV rows past it
/// are overwritten by the next pass. The head runs on every row with the
/// one-row decode GEMV's arithmetic, and the sampler is the one
/// `runRawCompletion` uses, so a pick is the token greedy decode would emit.
///
/// The features are the raw residual after each of the drafter's target
/// layers (`featureLayers`), concatenated per row in that order, in
/// `SpeculativeBlockSession.features`: a verify or prompt prefill writes row
/// `position - start`, a decode step row 0.

/// Pipelines of the separately compiled `speculative` shader module.
final class SpeculativeKernels {
    let captureRows: MTLComputePipelineState
    let gemm: MTLComputePipelineState
    let rmsNorm: MTLComputePipelineState
    let headNormRope: MTLComputePipelineState
    let attention: MTLComputePipelineState
    let swiglu: MTLComputePipelineState
    let top1: MTLComputePipelineState
    let gemmSplitK: MTLComputePipelineState
    let splitKReduce: MTLComputePipelineState
    /// The block products' skinny kernel (`skinny`'s function).
    let gemmSkinny: MTLComputePipelineState
    let skinny: DFlashSkinnyKernel
    let gemmQ4Skinny: MTLComputePipelineState
    let argmaxTiles: MTLComputePipelineState
    let argmaxRows: MTLComputePipelineState
    /// Ids one `spec_argmax_tiles` threadgroup scans.
    static let argmaxTile = 4096
    /// `dflash_head_q4_rows` for 1 ... `headRowsPerPass` rows (index rows - 1).
    let headRows: [MTLComputePipelineState]
    /// Rows one `dflash_head_q4_rows` dispatch takes (its register budget).
    static let headRowsPerPass = 8
    /// Query heads per K/V head, and block rows per threadgroup, that
    /// `dflash_block_attention_group` takes (its register arrays).
    static let attentionGroupMax = 4
    static let attentionRowsMax = 2
    private let library: MTLLibrary
    private let device: MTLDevice
    private var attentionGroups: [Int: MTLComputePipelineState] = [:]

    init(device: MTLDevice, skinny: DFlashSkinnyKernel = .configured) throws {
        let library = try MetalContext.moduleLibrary(device: device, module: "speculative")
        self.library = library
        self.device = device
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try device.makeComputePipelineState(function: function)
        }
        captureRows = try make("spec_capture_rows")
        gemm = try make("dflash_gemm_bf16")
        rmsNorm = try make("dflash_rmsnorm_rows")
        headNormRope = try make("dflash_head_norm_rope")
        attention = try make("dflash_block_attention")
        swiglu = try make("dflash_swiglu")
        top1 = try make("dflash_top1")
        gemmSplitK = try make("dflash_gemm_bf16_splitk")
        splitKReduce = try make("dflash_splitk_reduce")
        gemmSkinny = try make(skinny.function)
        self.skinny = skinny
        gemmQ4Skinny = try make("dflash_gemm_q4_skinny")
        argmaxTiles = try make("spec_argmax_tiles")
        argmaxRows = try make("spec_argmax_rows")
        headRows = try (1...Self.headRowsPerPass).map { rows in
            let values = MTLFunctionConstantValues()
            var count = UInt32(rows)
            values.setConstantValue(&count, type: .uint, index: 0)
            let function = try library.makeFunction(
                name: "dflash_head_q4_rows", constantValues: values)
            return try device.makeComputePipelineState(function: function)
        }
    }

    /// `dflash_block_attention_group` for `group` query heads per K/V head
    /// and `rows` block rows per threadgroup, made on first use (the drafter
    /// asks at load, so no pass waits on a compile).
    func attentionGroup(group: Int, rows: Int) throws -> MTLComputePipelineState {
        precondition((1...Self.attentionGroupMax).contains(group))
        precondition((1...Self.attentionRowsMax).contains(rows))
        let key = group * 16 + rows
        if let made = attentionGroups[key] { return made }
        let values = MTLFunctionConstantValues()
        var g = UInt32(group)
        var r = UInt32(rows)
        values.setConstantValue(&g, type: .uint, index: 1)
        values.setConstantValue(&r, type: .uint, index: 2)
        let function = try library.makeFunction(
            name: "dflash_block_attention_group", constantValues: values)
        let made = try device.makeComputePipelineState(function: function)
        attentionGroups[key] = made
        return made
    }

    /// Whether the multi-row head takes a 4-bit head of width `k`.
    static func headRowsAccept(bits: Int, k: Int) -> Bool {
        bits == 4 && k > 0 && k % 8 == 0 && k % Quantization.groupSize == 0
            && Quantization.groupSize % 8 == 0
    }

    /// `[rows, n]` fp16 logits of `x` (`[rows, k]` fp16) against a 4-bit
    /// affine head, `headRowsPerPass` rows a dispatch, each dispatch reading
    /// the head once.
    func encodeHeadRows(
        _ cb: MTLCommandBuffer, weights: MTLBuffer, weightsOffset: Int, scales: MTLBuffer,
        scalesOffset: Int, biases: MTLBuffer, biasesOffset: Int, x: MTLBuffer, xOffset: Int,
        rows: Int, logits: MTLBuffer, n: Int, k: Int
    ) throws {
        let half = MemoryLayout<Float16>.stride
        var done = 0
        while done < rows {
            let chunk = min(Self.headRowsPerPass, rows - done)
            guard let encoder = cb.timedComputeEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            encoder.setComputePipelineState(headRows[chunk - 1])
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(x, offset: xOffset + done * k * half, index: 3)
            encoder.setBuffer(logits, offset: done * n * half, index: 4)
            var p = (UInt32(n), UInt32(k), UInt32(Quantization.groupSize))
            encoder.setBytes(&p.0, length: 4, index: 5)
            encoder.setBytes(&p.1, length: 4, index: 6)
            encoder.setBytes(&p.2, length: 4, index: 7)
            // Two simdgroups of four output columns each per threadgroup.
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            encoder.releaseEncoder()
            done += chunk
        }
    }

    /// Stage 1 of the rows argmax: row `row`'s `v` probabilities into its
    /// per-tile maxima, `tiles` a row, in `tileVal` / `tileIdx`.
    func encodeArgmaxTiles(
        _ cb: MTLCommandBuffer, probs: MTLBuffer, v: Int, row: Int, tiles: Int,
        tileVal: MTLBuffer, tileIdx: MTLBuffer
    ) throws {
        guard let encoder = cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(argmaxTiles)
        encoder.setBuffer(probs, offset: 0, index: 0)
        encoder.setBuffer(tileVal, offset: 0, index: 1)
        encoder.setBuffer(tileIdx, offset: 0, index: 2)
        var p = (UInt32(v), UInt32(row), UInt32(tiles))
        encoder.setBytes(&p.0, length: 4, index: 3)
        encoder.setBytes(&p.1, length: 4, index: 4)
        encoder.setBytes(&p.2, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (v + Self.argmaxTile - 1) / Self.argmaxTile, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Stage 2: rows `0 ..< rows`' picks from their tiles into `picks`.
    func encodeArgmaxRows(
        _ cb: MTLCommandBuffer, rows: Int, tiles: Int, tileVal: MTLBuffer, tileIdx: MTLBuffer,
        picks: MTLBuffer
    ) throws {
        guard let encoder = cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(argmaxRows)
        encoder.setBuffer(tileVal, offset: 0, index: 0)
        encoder.setBuffer(tileIdx, offset: 0, index: 1)
        encoder.setBuffer(picks, offset: 0, index: 2)
        var t = UInt32(tiles)
        encoder.setBytes(&t, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    func encodeCapture(
        _ cb: MTLCommandBuffer, source: MTLBuffer, sourceOffset: Int = 0, rows: Int,
        hidden: Int, into features: MTLBuffer, row: Int, rowStride: Int, column: Int
    ) throws {
        guard let encoder = cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(captureRows)
        encoder.setBuffer(source, offset: sourceOffset, index: 0)
        encoder.setBuffer(features, offset: 0, index: 1)
        var p = (UInt32(hidden), UInt32(rows), UInt32(rowStride), UInt32(column), UInt32(row))
        encoder.setBytes(&p.0, length: 4, index: 2)
        encoder.setBytes(&p.1, length: 4, index: 3)
        encoder.setBytes(&p.2, length: 4, index: 4)
        encoder.setBytes(&p.3, length: 4, index: 5)
        encoder.setBytes(&p.4, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (hidden + 255) / 256, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.releaseEncoder()
    }
}

/// The buffers and armed state of a block speculative loop on one runner.
///
/// unchecked-invariant: read and written only by the runner that made it,
/// inside its forward-step gate, and by the loop that drives that runner one
/// call at a time.
public final class SpeculativeBlockSession: @unchecked Sendable {
    /// Rows a pass may verify: 2 ... 16 (the verify-rows kernels' range).
    public let maxRows: Int
    /// Target layers whose output residual the drafter reads, in its order.
    public let featureLayers: [Int]
    /// Feature rows a prompt prefill may capture in one call.
    public let featureRowCapacity: Int
    public let hidden: Int
    /// fp16 `[featureRowCapacity, featureLayers.count * hidden]`.
    public let features: MTLBuffer
    public var featureWidth: Int { featureLayers.count * hidden }
    let kernels: SpeculativeKernels
    let headVocab: Int
    /// The rows head's output, fp16 `[maxRows, headVocab]`.
    let headLogits: MTLBuffer
    /// Each row's logits on their own, for the sampler (which reads a whole
    /// buffer); row 0 is also a decode step's logits.
    let rowLogits: [MTLBuffer]
    let probs: MTLBuffer
    let picks: [MTLBuffer]
    let normedRows: MTLBuffer
    let sampler: Sampler
    /// The drafter's head: the prefill's tiled QMM over the target's head,
    /// reading it once for all of a block's rows (a draft need not be exact).
    let draftHead: PrefillAffineSimdgroupQMM

    /// The drafter's head on 16-row tiles (`prefill_dense_qmm_16x<edge>`,
    /// 4-bit), by column edge.
    let draftHead16: [Int: MTLComputePipelineState]

    /// How the drafter's head runs (`EMONE_DFLASH_HEAD`): `rows` reads the
    /// target's head once per eight rows on `dflash_head_q4_rows`; `qmm16`
    /// once on the prefill's tiled QMM with 16-row tiles; `qmm` the same with
    /// 32-row tiles; `exact` the decode GEMV, once per row; `auto` (default)
    /// `rows` for four rows or fewer and `qmm16` above (`rows` grew about
    /// 0.45 GPU ms a row in the 5fc595e runs; a tile costs the same for any
    /// count up to its 16 rows).
    /// A draft need not be exact, so this moves time and near-tie picks
    /// only; the verify head is always exact.
    public enum DraftHeadMode: String, Sendable {
        case auto, rows, qmm16, qmm, exact

        /// The head for `rows` rows: `auto` resolved.
        func resolved(rows: Int) -> DraftHeadMode {
            guard self == .auto else { return self }
            return rows <= 4 ? .rows : .qmm16
        }
    }
    public internal(set) var draftHeadMode: DraftHeadMode =
        DraftHeadMode(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_HEAD"] ?? "")
        ?? .auto

    /// How a verify block's greedy picks are taken (`EMONE_DFLASH_PICKS`):
    /// `rows` (default) runs the sampler's own softmax front-end per row and
    /// one argmax over every row at once (`spec_argmax_tiles` / `_rows`), the
    /// id the sampler's greedy kernel returns without its one-threadgroup
    /// pass per row; `sampler` runs the whole sampler per row.
    public enum VerifyPicksMode: String, Sendable {
        case rows, sampler
    }
    public internal(set) var verifyPicksMode: VerifyPicksMode =
        VerifyPicksMode(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_PICKS"] ?? "")
        ?? .rows
    /// Per-tile maxima of the rows argmax, `[maxRows, argmaxTiles]`.
    let argmaxTiles: Int
    let tileVal: MTLBuffer
    let tileIdx: MTLBuffer
    /// The rows argmax's picks, `[maxRows]` UInt32.
    let rowPicks: MTLBuffer

    /// GPU milliseconds of the verify passes' exact heads and picks, and how
    /// many passes. Under `DFlashDrafter.splitTiming` the head GEMV (with its
    /// norms) and the picks run on separate command buffers, split below.
    public internal(set) var verifyHeadMillis = 0.0
    public internal(set) var verifyHeadPasses = 0
    public internal(set) var verifyGemvMillis = 0.0
    public internal(set) var verifyPicksMillis = 0.0

    /// Verify passes of one row count: how many, their wall time from the
    /// exactness check to the picks, and under EMONE_KERNEL_STATS each
    /// recorded role's GPU time and the recorded buffers' merged busy time
    /// (with EMONE_PREFILL_SPLIT=1 every stage is its own role).
    public struct VerifyRowsProfile: Sendable {
        public internal(set) var passes = 0
        public internal(set) var wallMillis = 0.0
        public internal(set) var busyMillis = 0.0
        public internal(set) var roleMillis: [String: Double] = [:]
    }
    /// Every verify pass so far, by row count.
    public internal(set) var verifyByRows: [Int: VerifyRowsProfile] = [:]

    /// Rows of the verify chunk in flight (0 outside one): the GDN layers
    /// checkpoint every row of a chunk this wide.
    var verifyingRows = 0
    /// Set while a prefill or verify captures features: row = position - base.
    var captureBase: Int?
    /// Set while a decode step captures its features, into row
    /// `decodeFeatureRow`.
    var decodeCapture = false
    var decodeFeatureRow = 0
    /// Prefill capture command buffers not yet awaited.
    var pendingCaptures: [MTLCommandBuffer] = []

    init(
        runner: RealForwardRunner, maxRows: Int, featureLayers: [Int], featureRowCapacity: Int,
        samplingVocab: Int, logitSoftcap: Float
    ) throws {
        let device = runner.ctx.device
        let cfg = runner.cfg
        self.maxRows = maxRows
        self.featureLayers = featureLayers
        self.featureRowCapacity = max(featureRowCapacity, maxRows)
        self.hidden = cfg.hiddenSize
        self.headVocab = cfg.vocabSize
        self.kernels = try SpeculativeKernels(device: device)
        let half = MemoryLayout<Float16>.stride
        func buffer(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard
                let made = device.makeBuffer(
                    length: max(16, bytes),
                    options: shared ? .storageModeShared : .storageModePrivate)
            else { throw MetalError.bufferAllocationFailed(label) }
            made.label = label
            return made
        }
        features = try buffer(
            self.featureRowCapacity * featureLayers.count * cfg.hiddenSize * half,
            "speculative.features")
        headLogits = try buffer(maxRows * cfg.vocabSize * half, "speculative.headLogits")
        // The sampler's penalty path edits logits on the host, so they are
        // shared, as `RawCompletionScratch.logits` is.
        rowLogits = try (0..<maxRows).map {
            try buffer(cfg.vocabSize * half, "speculative.rowLogits\($0)", shared: true)
        }
        probs = try buffer(cfg.vocabSize * half, "speculative.probs", shared: true)
        picks = try (0..<maxRows).map {
            try buffer(MemoryLayout<UInt32>.stride, "speculative.pick\($0)", shared: true)
        }
        normedRows = try buffer(maxRows * cfg.hiddenSize * half, "speculative.normedRows")
        let pickVocab = RawCompletionScratch.samplingVocabulary(
            head: cfg.vocabSize, tokenizer: samplingVocab)
        sampler = try Sampler(context: runner.ctx, vocab: pickVocab, logitSoftcap: logitSoftcap)
        draftHead = try PrefillAffineSimdgroupQMM(context: runner.ctx)
        var head16: [Int: MTLComputePipelineState] = [:]
        for edge in [32, 64] {
            head16[edge] = try runner.ctx.pipeline(
                "prefill_dense_qmm_16x\(edge)",
                constants: [MetalFunctionConstant(index: 78, value: .uint32(4))])
        }
        draftHead16 = head16
        let tiles = (pickVocab + SpeculativeKernels.argmaxTile - 1) / SpeculativeKernels.argmaxTile
        argmaxTiles = tiles
        tileVal = try buffer(maxRows * tiles * 4, "speculative.tileVal")
        tileIdx = try buffer(maxRows * tiles * 4, "speculative.tileIdx")
        rowPicks = try buffer(maxRows * 4, "speculative.rowPicks", shared: true)
    }

    /// `[rows, n]` fp16 logits of `x` (`[rows, k]` fp16) against a 4-bit
    /// affine head on 16-row tiles; false when the shape does not fit them.
    func encodeDraftHead16(
        _ cb: MTLCommandBuffer, weights: MTLBuffer, weightsOffset: Int, scales: MTLBuffer,
        scalesOffset: Int, biases: MTLBuffer, biasesOffset: Int, x: MTLBuffer, xOffset: Int,
        rows: Int, logits: MTLBuffer, n: Int, k: Int
    ) throws -> Bool {
        let edge = n % 64 == 0 ? 64 : 32
        guard rows > 0, n % 32 == 0, k > 0, k % Quantization.groupSize == 0,
            let pipeline = draftHead16[edge]
        else { return false }
        guard let encoder = cb.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(logits, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: weightsOffset, index: 2)
        var m = UInt32(rows)
        encoder.setBytes(&m, length: 4, index: 3)
        var params: [UInt32] = [
            UInt32(n), UInt32(k), 0, 0, 0, 0, 0, 0, UInt32(Quantization.groupSize),
        ]
        encoder.setBytes(&params, length: params.count * 4, index: 4)
        encoder.setBuffer(scales, offset: scalesOffset, index: 5)
        encoder.setBuffer(biases, offset: biasesOffset, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: n / edge, height: (rows + 15) / 16, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.releaseEncoder()
        return true
    }
}

public enum SpeculativeBlockError: Error, CustomStringConvertible, Equatable {
    case unsupported(String)

    public var description: String {
        switch self {
        case .unsupported(let reason): "speculative block: \(reason)"
        }
    }
}

extension RealForwardRunner {
    /// Arms this runner for a block speculative loop and returns its session.
    /// Needs the verify-rows kernels (`EMONE_VERIFY_ROWS=1`), whose rows are
    /// decode's arithmetic: without them a verified row can differ from what
    /// decode would pick, and the loop would not be lossless.
    public func makeSpeculativeBlockSession(
        maxRows: Int, featureLayers: [Int], featureRowCapacity: Int,
        samplingVocab: Int, logitSoftcap: Float
    ) throws -> SpeculativeBlockSession {
        if let refusal = decisionReadoutRefusal { throw SpeculativeBlockError.unsupported(refusal) }
        // A speculative block keeps a prefix of its rows, which the branch
        // point's PLE window and indexer tail do not cover (they restore the
        // whole block's start, not row r); refused until the block commits
        // them per row.
        if pleBlock != nil {
            throw SpeculativeBlockError.unsupported("cannot keep a PLE window per row")
        }
        if qsaIndexer != nil {
            throw SpeculativeBlockError.unsupported("cannot keep a QSA indexer per row")
        }
        guard Self.verifyRows else {
            throw SpeculativeBlockError.unsupported(
                "needs EMONE_VERIFY_ROWS=1 (verify on decode's arithmetic)")
        }
        guard (2...Self.verifyRowsMax).contains(maxRows) else {
            throw SpeculativeBlockError.unsupported(
                "rows per pass must be 2 ... \(Self.verifyRowsMax), not \(maxRows)")
        }
        guard !featureLayers.isEmpty,
            featureLayers.allSatisfy({ (0..<(cfg.numLayers - 1)).contains($0) }),
            Set(featureLayers).count == featureLayers.count
        else {
            throw SpeculativeBlockError.unsupported(
                "feature layers must be distinct and below the last layer: \(featureLayers)")
        }
        guard residualStreamCount == 1, hyperConnection == nil else {
            throw SpeculativeBlockError.unsupported("one residual stream only")
        }
        guard model.lmHeadWeightBits == 4 else {
            throw SpeculativeBlockError.unsupported("needs a 4-bit LM head")
        }
        guard !useFusedGreedyHead else {
            throw SpeculativeBlockError.unsupported(
                "needs the logits head (forceLogitsHead), as the server runs")
        }
        try gdnState?.ensureBlockCheckpoints(device: ctx.device, rows: maxRows - 1)
        let session = try SpeculativeBlockSession(
            runner: self, maxRows: maxRows, featureLayers: featureLayers,
            featureRowCapacity: featureRowCapacity, samplingVocab: samplingVocab,
            logitSoftcap: logitSoftcap)
        speculativeBlock = session
        return session
    }

    /// The per-layer prefill hook: the chunk's rows of layer `layer`'s output
    /// into the feature buffer, on a command buffer committed after the
    /// layer's own (one queue runs them in order), awaited once at the end.
    func captureSpeculativeFeatures(
        layer: Int, hidden: MTLBuffer, startPosition: Int, tokenCount t: Int
    ) throws {
        guard let session = speculativeBlock, let base = session.captureBase,
            let slot = session.featureLayers.firstIndex(of: layer)
        else { return }
        let row = startPosition - base
        guard row >= 0, row + t <= session.featureRowCapacity else {
            throw SpeculativeBlockError.unsupported(
                "feature rows \(row) ..< \(row + t) exceed \(session.featureRowCapacity)")
        }
        guard let cb = ctx.queue.makeCommandBuffer() else { throw MetalError.commandEncoderFailed }
        cb.label = "speculative.capture"
        try session.kernels.encodeCapture(
            cb, source: hidden, rows: t, hidden: cfg.hiddenSize, into: session.features,
            row: row, rowStride: session.featureWidth, column: slot * cfg.hiddenSize)
        cb.commitEncoded()
        session.pendingCaptures.append(cb)
    }

    /// The decode hook, at the top of layer `layer`: the residual entering it
    /// is layer `layer - 1`'s output, captured into the step's feature row on the
    /// layer's own command buffer, ahead of the entry norm that reads it.
    func encodeSpeculativeDecodeCapture(
        commandBuffer: MTLCommandBuffer, layer: Int, hidden: MTLBuffer
    ) throws {
        guard let session = speculativeBlock, session.decodeCapture, layer > 0,
            let slot = session.featureLayers.firstIndex(of: layer - 1)
        else { return }
        try session.kernels.encodeCapture(
            commandBuffer, source: hidden, rows: 1, hidden: cfg.hiddenSize,
            into: session.features, row: session.decodeFeatureRow,
            rowStride: session.featureWidth, column: slot * cfg.hiddenSize)
    }

    private func awaitSpeculativeCapture(_ session: SpeculativeBlockSession) throws {
        let pending = session.pendingCaptures
        session.pendingCaptures.removeAll()
        for cb in pending {
            try waitForCompletion(cb)
            recordKernelGPU(role: "speculative_capture", cb)
        }
    }

    /// The prompt's chunked prefill, span by span exactly as one
    /// `prefillChunked` call would cut it (so its numerics are the ordinary
    /// prefill's), capturing each span's features into rows `0 ..< count`
    /// and handing `count` to `onSpan` before the next span overwrites them.
    /// Returns the greedy pick after the last token.
    public func prefillCapturingFeatures(
        tokens: ArraySlice<Int32>, startPosition: Int, config: PrefillRuntimeConfig,
        onSpan: (Int) throws -> Void
    ) async throws -> Int32 {
        guard let session = speculativeBlock else {
            throw SpeculativeBlockError.unsupported("no session")
        }
        let capacity = session.featureRowCapacity
        guard config.chunkTokens <= capacity || tokens.count <= capacity else {
            throw SpeculativeBlockError.unsupported(
                "prefill chunks of \(config.chunkTokens) exceed the feature buffer's "
                    + "\(session.featureRowCapacity) rows")
        }
        let spans = PrefillChunkPlanner.spans(
            tokenCount: tokens.count, startPosition: startPosition, config: config)
        for span in spans {
            let lower = tokens.index(tokens.startIndex, offsetBy: span.tokenOffset)
            let upper = tokens.index(lower, offsetBy: span.tokenCount)
            session.captureBase = span.startPosition
            defer { session.captureBase = nil }
            _ = try await prefillChunked(
                tokens: tokens[lower..<upper], startPosition: span.startPosition,
                outputMode: .logits, config: config, into: session.rowLogits[0],
                onProgress: { _ in })
            try awaitSpeculativeCapture(session)
            try onSpan(span.tokenCount)
        }
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "speculative.sample"
        try encodeSpeculativePicks(cb, session: session, rows: 1)
        cb.commitEncoded()
        try waitForCompletion(cb)
        return readSpeculativePicks(session, rows: 1)[0]
    }

    /// Whether a verify of `rows` rows can run on decode's exact arithmetic
    /// now: the verify-rows kernels take it, and every routed expert is
    /// resident. A chunk that is not takes the streamed expert tiles, which
    /// round differently from decode, so a pick there may not be decode's.
    /// Call under the step gate: it refreshes the resident address tables,
    /// and starts filling the cache when it is not full yet.
    private func speculativeVerifyIsExact(rows: Int) throws -> Bool {
        guard Self.takesVerifyRows(rows), residentPrefillRefusal(tokenCount: rows) == nil
        else { return false }
        return try prepareResidentDecode(warm: true)
    }

    /// Whether every routed expert is resident, so verify passes are exact.
    public func speculativeVerifyReady(rows: Int) async throws -> Bool {
        try await forwardStepGate.acquire()
        do {
            let ready = try speculativeVerifyIsExact(rows: rows)
            await forwardStepGate.release()
            return ready
        } catch {
            await forwardStepGate.release()
            throw error
        }
    }

    /// Verifies `tokens` (the last committed token, then the drafts) at
    /// `startPosition`: returns each row's greedy pick, as decode would make
    /// it after that row. Features land in rows `0 ..< tokens.count`. The KV
    /// cursor ends past the whole block; `commitSpeculativeBlock` keeps a
    /// prefix and rolls the rest back.
    ///
    /// Returns nil, having run nothing, when the block could not run on
    /// decode's exact arithmetic (`speculativeVerifyIsExact`): the caller
    /// takes a plain decode step instead, so the output stays decode's.
    public func verifySpeculativeBlock(
        tokens: [Int32], startPosition: Int, config: PrefillRuntimeConfig
    ) async throws -> [Int32]? {
        guard let session = speculativeBlock else {
            throw SpeculativeBlockError.unsupported("no session")
        }
        let rows = tokens.count
        guard (2...session.maxRows).contains(rows) else {
            throw SpeculativeBlockError.unsupported(
                "\(rows) rows, session allows 2 ... \(session.maxRows)")
        }
        try await forwardStepGate.acquire()
        do {
            guard try speculativeVerifyIsExact(rows: rows) else {
                await forwardStepGate.release()
                return nil
            }
        } catch {
            await forwardStepGate.release()
            throw error
        }
        forwardActivityCount &+= 1
        let started = DispatchTime.now().uptimeNanoseconds
        let mark = kernelGPUTimings.count
        session.verifyingRows = rows
        session.captureBase = startPosition
        defer {
            session.verifyingRows = 0
            session.captureBase = nil
        }
        do {
            try prefillChunkState.requireClean(operation: "verifySpeculativeBlock")
            defer { resetExpertUseCountsAfterPrefill() }
            try requireQSADensePrefill(visibleKeys: startPosition + rows)
            releasePrefillCacheWiring()
            try validateChunkedPrefill(
                tokens: tokens[...], startPosition: startPosition, config: config, slot: 0)
            let scratch = try ensurePrefillScratch(config: config)
            do {
                try await executePrefillChunk(
                    tokens: tokens[...], startPosition: startPosition, outputMode: .logits,
                    logits: session.headLogits, scratch: scratch, config: config,
                    writeFinalHead: false)
                // The check above makes this hold; a block that still took
                // the streamed tiles would not be decode's, so it is dropped.
                guard residentPrefillChunk else {
                    throw SpeculativeBlockError.unsupported(
                        "the verify block left the resident (exact) path")
                }
            } catch {
                try? awaitSpeculativeCapture(session)
                reset()
                throw error
            }
            try awaitSpeculativeCapture(session)
            let picks = try verifyHeadPicks(session: session, hidden: scratch.hidden, rows: rows)
            foldVerifyProfile(session, rows: rows, since: mark, started: started)
            await forwardStepGate.release()
            return picks
        } catch {
            await forwardStepGate.release()
            throw error
        }
    }

    /// The verify block's exact head on `rows` rows of `hidden` (decode's
    /// final norm and head GEMV arithmetic per row), then each row's greedy
    /// pick as decode's sampler would make it. Under split timing the head
    /// and the picks run on separate command buffers.
    private func verifyHeadPicks(
        session: SpeculativeBlockSession, hidden: MTLBuffer, rows: Int
    ) throws -> [Int32] {
        let split = DFlashDrafter.splitTiming
        guard var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "speculative.head"
        let finalNorm = try model.finalNorm()
        let lm = try model.lmHead()
        try prefillFinalRowHead.encodeLogitsRows(
            commandBuffer: cb, hiddenBlock: hidden, rows: rows,
            rowStrideElements: cfg.hiddenSize,
            normWeight: finalNorm.buffer, normWeightOffset: Int(finalNorm.offset),
            weights: lm.buffer, weightsOffset: Int(lm.offset),
            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
            normedRows: session.normedRows, logits: session.headLogits,
            d: UInt32(cfg.hiddenSize), vocab: UInt32(cfg.vocabSize), rmsEps: 1e-6)
        var gpuMillis = 0.0
        if split {
            cb.commitEncoded()
            try waitForCompletion(cb)
            let gemv = max(0, cb.gpuEndTime - cb.gpuStartTime) * 1000
            session.verifyGemvMillis += gemv
            gpuMillis += gemv
            guard let next = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            cb = next
            cb.label = "speculative.picks"
        }
        guard let blit = cb.blitEncoder() else { throw MetalError.commandEncoderFailed }
        let rowBytes = cfg.vocabSize * MemoryLayout<Float16>.stride
        for row in 0..<rows {
            blit.copy(
                from: session.headLogits, sourceOffset: row * rowBytes,
                to: session.rowLogits[row], destinationOffset: 0, size: rowBytes)
        }
        blit.endEncoding()
        let byRows = session.verifyPicksMode == .rows
        if byRows {
            try encodeSpeculativeGreedyRows(cb, session: session, rows: rows)
        } else {
            try encodeSpeculativePicks(cb, session: session, rows: rows)
        }
        cb.commitEncoded()
        try waitForCompletion(cb)
        recordKernelGPU(role: "speculative_head", cb)
        let last = max(0, cb.gpuEndTime - cb.gpuStartTime) * 1000
        if split { session.verifyPicksMillis += last }
        gpuMillis += last
        if gpuMillis > 0 {
            session.verifyHeadMillis += gpuMillis
            session.verifyHeadPasses += 1
        }
        return byRows
            ? readSpeculativeRowPicks(session, rows: rows)
            : readSpeculativePicks(session, rows: rows)
    }

    /// Keeps rows `0 ..< keepRows` of the last verify pass (`passRows` rows
    /// from `startPosition`): restores the GDN state and conv tails written
    /// after row `keepRows - 1`, and moves the KV cursor to the first row
    /// dropped. Keeping every row changes nothing.
    public func commitSpeculativeBlock(
        keepRows: Int, passRows: Int, startPosition: Int
    ) async throws {
        guard (1...passRows).contains(keepRows) else {
            throw SpeculativeBlockError.unsupported("keep \(keepRows) of \(passRows) rows")
        }
        guard keepRows < passRows else { return }
        try await forwardStepGate.acquire()
        do {
            guard let kv else { throw SpeculativeBlockError.unsupported("no KV cache") }
            if let gdnState {
                guard let cb = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                cb.label = "speculative.restore"
                try gdnState.encodeBlockRestore(commandBuffer: cb, row: keepRows - 1)
                cb.commitEncoded()
                try waitForCompletion(cb)
            }
            try kv.rewind(slot: 0, to: startPosition + keepRows)
            resetTransientState()
            await forwardStepGate.release()
        } catch {
            await forwardStepGate.release()
            throw error
        }
    }

    /// One ordinary decode step that also captures its features into
    /// `featureRow` (steps taken without drafting fill rows one after
    /// another for the next draft), returning the greedy pick after it.
    public func decodeSpeculativeStep(
        token: Int32, position: Int, featureRow: Int = 0
    ) async throws -> Int32 {
        guard let session = speculativeBlock else {
            throw SpeculativeBlockError.unsupported("no session")
        }
        guard (0..<session.featureRowCapacity).contains(featureRow) else {
            throw SpeculativeBlockError.unsupported(
                "feature row \(featureRow) exceeds \(session.featureRowCapacity)")
        }
        session.decodeCapture = true
        session.decodeFeatureRow = featureRow
        defer {
            session.decodeCapture = false
            session.decodeFeatureRow = 0
        }
        try await produce(token: token, position: position, into: session.rowLogits[0])
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "speculative.sample"
        try encodeSpeculativePicks(cb, session: session, rows: 1)
        cb.commitEncoded()
        try waitForCompletion(cb)
        return readSpeculativePicks(session, rows: 1)[0]
    }

    /// Greedy picks of rows `0 ..< rows` of `rowLogits` into
    /// `session.rowPicks`, the ids decode's sampler would pick: each row's
    /// probabilities from the sampler's own front-end (the bits its greedy
    /// kernel reads), then one argmax over all the rows (the lowest id among
    /// a row's maxima, as that kernel returns), in place of one
    /// single-threadgroup argmax pass per row.
    func encodeSpeculativeGreedyRows(
        _ cb: MTLCommandBuffer, session: SpeculativeBlockSession, rows: Int
    ) throws {
        let v = session.sampler.vocab
        for row in 0..<rows {
            try session.sampler.encodeProbabilities(
                commandBuffer: cb, logits: session.rowLogits[row], probs: session.probs)
            try session.kernels.encodeArgmaxTiles(
                cb, probs: session.probs, v: v, row: row, tiles: session.argmaxTiles,
                tileVal: session.tileVal, tileIdx: session.tileIdx)
        }
        try session.kernels.encodeArgmaxRows(
            cb, rows: rows, tiles: session.argmaxTiles, tileVal: session.tileVal,
            tileIdx: session.tileIdx, picks: session.rowPicks)
    }

    func readSpeculativeRowPicks(_ session: SpeculativeBlockSession, rows: Int) -> [Int32] {
        let picks = session.rowPicks.contents().bindMemory(to: UInt32.self, capacity: rows)
        return (0..<rows).map { Int32(bitPattern: picks[$0]) }
    }

    /// Greedy picks of rows `0 ..< rows` of `rowLogits`, on decode's sampler.
    func encodeSpeculativePicks(
        _ cb: MTLCommandBuffer, session: SpeculativeBlockSession, rows: Int
    ) throws {
        let greedy = GenerationConfig(
            maxNewTokens: 1, temperature: 0, topK: nil, topP: nil, presencePenalty: 0,
            minP: 0, repetitionPenalty: 1, seed: 0)
        for row in 0..<rows {
            try session.sampler.sample(
                commandBuffer: cb, logits: session.rowLogits[row], probs: session.probs,
                history: [], config: greedy, position: 0, outToken: session.picks[row])
        }
    }

    func readSpeculativePicks(_ session: SpeculativeBlockSession, rows: Int) -> [Int32] {
        (0..<rows).map { row in
            Int32(bitPattern: session.picks[row].contents().load(as: UInt32.self))
        }
    }

    /// For rows `0 ..< rows` of the logits the last verify block or decode
    /// step wrote: the probability the sampler's softmax gives the row's most
    /// likely token (the target's confidence in its own pick), worked out on
    /// the host. For traces; nothing decides on it.
    public func speculativeTopProbabilities(rows: Int) -> [Float] {
        guard let session = speculativeBlock else { return [] }
        let sampler = session.sampler
        return (0..<min(rows, session.maxRows)).map { row in
            Self.topProbability(
                session.rowLogits[row], count: sampler.vocab, softcap: sampler.logitSoftcap)
        }
    }

    /// The largest softmax probability of `count` fp16 logits, capped as the
    /// sampler caps them when `softcap` is positive; 0 if none is finite.
    static func topProbability(_ logits: MTLBuffer, count: Int, softcap: Float) -> Float {
        let raw = logits.contents().bindMemory(to: Float16.self, capacity: count)
        var values = [Float](repeating: -.infinity, count: count)
        var top = -Float.infinity
        for index in 0..<count {
            var value = Float(raw[index])
            if softcap > 0 { value = softcap * tanhf(value / softcap) }
            guard !value.isNaN else { continue }
            values[index] = value
            top = max(top, value)
        }
        guard top.isFinite else { return 0 }
        var sum: Float = 0
        for value in values { sum += expf(value - top) }
        return 1 / sum
    }
}

// MARK: - What a block drafter borrows from the target

extension RealForwardRunner {
    /// The raw embedding of `token` (no `sqrt(hidden)` scale) into `out` at
    /// offset 0, on `commandBuffer`: a block drafter embeds with the target's
    /// own table.
    func encodeRawTokenEmbedding(
        commandBuffer: MTLCommandBuffer, token: Int32, out: MTLBuffer
    ) throws {
        let emb = try model.embedding()
        let d = UInt32(cfg.hiddenSize)
        if let affineEmbed {
            try affineEmbed.encode(
                commandBuffer: commandBuffer,
                table: emb.buffer, tableOffset: Int(emb.offset),
                scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                out: out, tokenId: UInt32(bitPattern: token),
                d: d, outScale: 1.0, vocab: UInt32(cfg.vocabSize))
        } else {
            try embedInt4.encode(
                commandBuffer: commandBuffer,
                table: emb.buffer, tableOffset: Int(emb.offset),
                scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                out: out, tokenId: UInt32(bitPattern: token),
                d: d, outScale: 1.0, vocab: UInt32(cfg.vocabSize))
        }
    }

    /// The target's LM head over `rows` rows the drafter has already normed,
    /// into `[rows, vocabSize]` FP16 logits. A draft needs no decode-exact
    /// head, so by the session's `draftHeadMode` this reads the head once per
    /// eight rows (`rows`) or once on the prefill's tiled QMM with 16- or
    /// 32-row tiles (`qmm16`, `qmm`) where those serve; the exact rows GEMV
    /// otherwise.
    func encodeLMHeadRows(
        commandBuffer: MTLCommandBuffer, x: MTLBuffer, xOffset: Int = 0, rows: Int,
        logits: MTLBuffer, vocab: Int? = nil
    ) throws {
        let lm = try model.lmHead()
        let bits = model.lmHeadWeightBits
        // The head's rows are the vocabulary in id order, so its first `n`
        // rows (and their scales) are the logits of ids 0 ..< n.
        let n = vocab ?? cfg.vocabSize
        precondition((1...cfg.vocabSize).contains(n), "head width \(n)")
        let mode = speculativeBlock?.draftHeadMode.resolved(rows: rows) ?? .exact
        if mode == .qmm16, bits == 4, let session = speculativeBlock {
            let encoded = try session.encodeDraftHead16(
                commandBuffer, weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                x: x, xOffset: xOffset, rows: rows, logits: logits,
                n: n, k: cfg.hiddenSize)
            if encoded { return }
        }
        if mode == .rows, let kernels = speculativeBlock?.kernels,
            SpeculativeKernels.headRowsAccept(bits: bits, k: cfg.hiddenSize)
        {
            try kernels.encodeHeadRows(
                commandBuffer, weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                x: x, xOffset: xOffset, rows: rows, logits: logits,
                n: n, k: cfg.hiddenSize)
            return
        }
        if mode == .qmm, rows >= 2, let qmm = speculativeBlock?.draftHead,
            qmm.accepts(bits: bits, n: n, k: cfg.hiddenSize)
        {
            try qmm.encode(
                commandBuffer: commandBuffer,
                weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                x: x, xOffset: xOffset, y: logits,
                t: rows, n: n, k: cfg.hiddenSize, bits: bits)
            return
        }
        try prefillFinalRowHead.encodeHeadRows(
            commandBuffer: commandBuffer, x: x, xOffset: xOffset, rows: rows,
            weights: lm.buffer, weightsOffset: Int(lm.offset),
            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
            logits: logits, d: UInt32(cfg.hiddenSize), vocab: UInt32(n))
    }

    /// The Metal context this runner encodes on, for a drafter that shares
    /// its queue (one queue runs both in order).
    var speculativeContext: MetalContext { ctx }
}
