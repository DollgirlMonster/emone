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
    /// `dflash_head_q4_rows` for 1 ... `headRowsPerPass` rows (index rows - 1).
    let headRows: [MTLComputePipelineState]
    /// Rows one `dflash_head_q4_rows` dispatch takes (its register budget).
    static let headRowsPerPass = 8

    init(device: MTLDevice) throws {
        let library = try MetalContext.moduleLibrary(device: device, module: "speculative")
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
        headRows = try (1...Self.headRowsPerPass).map { rows in
            let values = MTLFunctionConstantValues()
            var count = UInt32(rows)
            values.setConstantValue(&count, type: .uint, index: 0)
            let function = try library.makeFunction(
                name: "dflash_head_q4_rows", constantValues: values)
            return try device.makeComputePipelineState(function: function)
        }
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

    /// How the drafter's head runs (`EMONE_DFLASH_HEAD`): `rows` (default)
    /// reads the target's head once per eight rows on `dflash_head_q4_rows`;
    /// `qmm` the prefill's tiled QMM (32-row tiles, padded); `exact` the
    /// decode GEMV, once per row. A draft need not be exact, so this moves
    /// time and near-tie picks only; the verify head is always exact.
    public enum DraftHeadMode: String, Sendable {
        case rows, qmm, exact
    }
    public internal(set) var draftHeadMode: DraftHeadMode =
        DraftHeadMode(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_HEAD"] ?? "")
        ?? .rows

    /// GPU milliseconds of the verify passes' exact heads and picks (one
    /// command buffer a pass), and how many passes.
    public internal(set) var verifyHeadMillis = 0.0
    public internal(set) var verifyHeadPasses = 0

    /// Rows of the verify chunk in flight (0 outside one): the GDN layers
    /// checkpoint every row of a chunk this wide.
    var verifyingRows = 0
    /// Set while a prefill or verify captures features: row = position - base.
    var captureBase: Int?
    /// Set while a decode step captures its features into row 0.
    var decodeCapture = false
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
        sampler = try Sampler(
            context: runner.ctx,
            vocab: RawCompletionScratch.samplingVocabulary(
                head: cfg.vocabSize, tokenizer: samplingVocab),
            logitSoftcap: logitSoftcap)
        draftHead = try PrefillAffineSimdgroupQMM(context: runner.ctx)
    }
}

public enum SpeculativeBlockError: Error, CustomStringConvertible, Equatable {
    case unsupported(String)

    public var description: String {
        switch self { case .unsupported(let reason): "speculative block: \(reason)" }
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
    /// is layer `layer - 1`'s output, captured into feature row 0 on the
    /// layer's own command buffer, ahead of the entry norm that reads it.
    func encodeSpeculativeDecodeCapture(
        commandBuffer: MTLCommandBuffer, layer: Int, hidden: MTLBuffer
    ) throws {
        guard let session = speculativeBlock, session.decodeCapture, layer > 0,
            let slot = session.featureLayers.firstIndex(of: layer - 1)
        else { return }
        try session.kernels.encodeCapture(
            commandBuffer, source: hidden, rows: 1, hidden: cfg.hiddenSize,
            into: session.features, row: 0, rowStride: session.featureWidth,
            column: slot * cfg.hiddenSize)
    }

    private func awaitSpeculativeCapture(_ session: SpeculativeBlockSession) throws {
        let pending = session.pendingCaptures
        session.pendingCaptures.removeAll()
        for cb in pending { try waitForCompletion(cb) }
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
        guard config.chunkTokens <= session.featureRowCapacity || tokens.count <= session.featureRowCapacity
        else {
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
            throw SpeculativeBlockError.unsupported("\(rows) rows, session allows 2 ... \(session.maxRows)")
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
            guard let cb = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            cb.label = "speculative.head"
            let finalNorm = try model.finalNorm()
            let lm = try model.lmHead()
            try prefillFinalRowHead.encodeLogitsRows(
                commandBuffer: cb, hiddenBlock: scratch.hidden, rows: rows,
                rowStrideElements: cfg.hiddenSize,
                normWeight: finalNorm.buffer, normWeightOffset: Int(finalNorm.offset),
                weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                normedRows: session.normedRows, logits: session.headLogits,
                d: UInt32(cfg.hiddenSize), vocab: UInt32(cfg.vocabSize), rmsEps: 1e-6)
            guard let blit = cb.blitEncoder() else { throw MetalError.commandEncoderFailed }
            let rowBytes = cfg.vocabSize * MemoryLayout<Float16>.stride
            for row in 0..<rows {
                blit.copy(
                    from: session.headLogits, sourceOffset: row * rowBytes,
                    to: session.rowLogits[row], destinationOffset: 0, size: rowBytes)
            }
            blit.endEncoding()
            try encodeSpeculativePicks(cb, session: session, rows: rows)
            cb.commitEncoded()
            try waitForCompletion(cb)
            recordKernelGPU(role: "speculative_head", cb)
            if cb.gpuEndTime > cb.gpuStartTime {
                session.verifyHeadMillis += (cb.gpuEndTime - cb.gpuStartTime) * 1000
                session.verifyHeadPasses += 1
            }
            let picks = readSpeculativePicks(session, rows: rows)
            await forwardStepGate.release()
            return picks
        } catch {
            await forwardStepGate.release()
            throw error
        }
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

    /// One ordinary decode step that also captures its features into row 0,
    /// returning the greedy pick after it.
    public func decodeSpeculativeStep(token: Int32, position: Int) async throws -> Int32 {
        guard let session = speculativeBlock else {
            throw SpeculativeBlockError.unsupported("no session")
        }
        session.decodeCapture = true
        defer { session.decodeCapture = false }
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

    /// Greedy picks of rows `0 ..< rows` of `rowLogits`, on decode's sampler.
    private func encodeSpeculativePicks(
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

    private func readSpeculativePicks(_ session: SpeculativeBlockSession, rows: Int) -> [Int32] {
        (0..<rows).map { row in
            Int32(bitPattern: session.picks[row].contents().load(as: UInt32.self))
        }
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
    /// eight rows (`rows`) or once on the prefill's tiled QMM (`qmm`) where
    /// either serves; the exact rows GEMV otherwise.
    func encodeLMHeadRows(
        commandBuffer: MTLCommandBuffer, x: MTLBuffer, xOffset: Int = 0, rows: Int,
        logits: MTLBuffer
    ) throws {
        let lm = try model.lmHead()
        let bits = model.lmHeadWeightBits
        let mode = speculativeBlock?.draftHeadMode ?? .exact
        if mode == .rows, let kernels = speculativeBlock?.kernels,
            SpeculativeKernels.headRowsAccept(bits: bits, k: cfg.hiddenSize)
        {
            try kernels.encodeHeadRows(
                commandBuffer, weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                x: x, xOffset: xOffset, rows: rows, logits: logits,
                n: cfg.vocabSize, k: cfg.hiddenSize)
            return
        }
        if mode == .qmm, rows >= 2, let qmm = speculativeBlock?.draftHead,
            qmm.accepts(bits: bits, n: cfg.vocabSize, k: cfg.hiddenSize)
        {
            try qmm.encode(
                commandBuffer: commandBuffer,
                weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                x: x, xOffset: xOffset, y: logits,
                t: rows, n: cfg.vocabSize, k: cfg.hiddenSize, bits: bits)
            return
        }
        try prefillFinalRowHead.encodeHeadRows(
            commandBuffer: commandBuffer, x: x, xOffset: xOffset, rows: rows,
            weights: lm.buffer, weightsOffset: Int(lm.offset),
            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
            logits: logits, d: UInt32(cfg.hiddenSize), vocab: UInt32(cfg.vocabSize))
    }

    /// The Metal context this runner encodes on, for a drafter that shares
    /// its queue (one queue runs both in order).
    var speculativeContext: MetalContext { ctx }
}

