import Foundation
import Metal

/// Qwen Sparse Attention's block indexer.
///
/// A small head set (4 heads of 128 against the attention's 24 of 256) scores
/// mean-pooled blocks of keys, and the attention is then restricted to the
/// highest-scoring blocks plus the ragged tail of the current query's own
/// block. Below `QSAExactness.maximumExactVisibleKeys` the selection is
/// vacuous and dense attention computes the same thing; past it, this is what
/// makes the model faithful rather than merely fluent.
///
/// Two caches, both per QSA layer:
///
/// - the **raw** indexer keys, cached before their norm and rope exactly as
///   the reference does, because a block's pooled vector is the mean of raw
///   members and normalizing first would change what is averaged;
/// - the **pooled** block vectors, post-norm and post-rope. Only the block
///   holding the newest token changes on a decode step, so a step repools one
///   block and leaves the history alone.
///
/// The block's rope position is `blockIndex * compressRatio` -- the position
/// of its first member, not the query's.
final class QSAIndexer {
    struct Weights {
        let queryProjection: TensorView
        let keyProjection: TensorView
        let queryNorm: TensorView
        let keyNorm: TensorView
    }

    let heads: Int
    let headDim: Int
    let compressRatio: Int
    let budget: Int
    let ropeTheta: Float

    private let ctx: MetalContext
    private let poolPSO: MTLComputePipelineState
    private let poolRangePSO: MTLComputePipelineState
    private let scorePSO: MTLComputePipelineState
    private let scoreRowsPSO: MTLComputePipelineState
    private let scoreRowsMMAPSO: MTLComputePipelineState

    /// Score a prefill chunk's blocks on the simdgroup matrix units
    /// (`qsa_block_scores_rows_mma`), on by default; `EMONE_QSA_SCORE_MMA=0`
    /// restores one thread per (query, block). The scores differ by float
    /// rounding, which can move a block across the budget cut; the surprisal
    /// A/B found no measurable change (docs/m1-prefill-spike.md, spike 10), and
    /// it cut the indexer from 17.0 s to 1.3 s on a ~17K-token M1 Max prefill.
    static let prefillScoresOnMatrixUnits =
        ProcessInfo.processInfo.environment["EMONE_QSA_SCORE_MMA"] != "0"
    /// Decode selection on the GPU; nil when the kernel is unavailable.
    private let selectPSO: MTLComputePipelineState?
    private let selectPrefillPSO: MTLComputePipelineState?
    private let rms: RMSNorm
    private let rope: RoPE
    private let gemv: SlotGEMV

    /// `[heads * headDim]` query scratch, normed and roped in place.
    private let queryBuf: MTLBuffer
    /// One token's raw key, before it joins the cache.
    private let keyBuf: MTLBuffer
    /// Per layer: `[capacity, headDim]` raw keys and
    /// `[capacity / compressRatio + 1, headDim]` pooled blocks.
    private var rawKeys: [Int: MTLBuffer] = [:]
    private var pooled: [Int: MTLBuffer] = [:]
    /// `[n_blocks]` float scores, and the `[capacity]` byte selection.
    private var scoresBuf: MTLBuffer
    private var keepBuf: MTLBuffer
    /// Compacted selection: `selectionWidth` ascending key indices per query,
    /// plus how many of them are valid. The mask form costs the attention
    /// kernel one byte-load per *visible* key per query per head, which is
    /// O(context) work to discover an O(budget) answer -- measured at 4.53s per
    /// layer-chunk at 10k context against 1.42s at 2.4k, where context and
    /// budget coincide. Compacted, the loop is the budget regardless of depth.
    private var keepIndexBuf: MTLBuffer?
    private var keepCountBuf: MTLBuffer?
    /// The context ceiling: the longest sequence this indexer may ever hold.
    private(set) var capacity: Int
    /// Positions the per-layer key stores hold now. They start at
    /// `min(capacity, initialStoredTokens)` and double as the context grows
    /// past it (`reserve(tokens:)`), so a 1M ceiling costs what a 262K one
    /// did until a conversation actually goes past 262K.
    private(set) var storedCapacity: Int
    private let initialStoredCapacity: Int
    /// 262,144: every model's native limit before Qwen 4, and what the stores
    /// were sized to before they could grow.
    static let initialStoredTokens = 262_144
    /// Chunk-sized scratch, grown on demand: a prefill chunk needs a query
    /// row and a selection row per token, which decode does not.
    private var queryRowsBuf: MTLBuffer?
    private var lastScoredBlocks = 0
    /// Blocks scored per query row by the most recent chunk pass.
    var scoredBlocksPerRow: Int { lastScoredBlocks }

    /// Cells a query keeps: the budget plus the tail block's extra members.
    var selectionWidth: Int { budget + compressRatio - 1 }

    init(
        context: MetalContext, config: SparseIndexerConfig,
        budget: Int? = nil,
        ropeTheta: Float, capacity: Int, weightBits: Int = 4,
        initialStoredTokens: Int = QSAIndexer.initialStoredTokens
    ) throws {
        precondition(config.enabled, "QSAIndexer requires a configured indexer")
        precondition(capacity > 0)
        precondition(initialStoredTokens > 0)
        self.initialStoredCapacity = min(capacity, initialStoredTokens)
        self.storedCapacity = min(capacity, initialStoredTokens)
        self.ctx = context
        self.heads = config.numHeads
        self.headDim = config.headDim
        self.compressRatio = config.compressRatio
        self.budget = budget ?? config.budget
        self.ropeTheta = ropeTheta
        self.capacity = capacity
        self.poolPSO = try context.pipeline("qsa_pool_block")
        self.poolRangePSO = try context.pipeline("qsa_pool_blocks")
        self.scorePSO = try context.pipeline("qsa_block_scores")
        self.scoreRowsPSO = try context.pipeline("qsa_block_scores_rows")
        self.scoreRowsMMAPSO = try context.pipeline("qsa_block_scores_rows_mma")
        self.selectPSO = try? context.pipeline("qsa_select_decode")
        self.selectPrefillPSO = try? context.pipeline("qsa_select_prefill")
        self.rms = try RMSNorm(context: context)
        self.rope = try RoPE(context: context)
        self.gemv = try SlotGEMV(context: context, weightBits: weightBits)
        let f16 = MemoryLayout<Float16>.stride
        guard
            let query = context.device.makeBuffer(
                length: heads * headDim * f16, options: .storageModeShared),
            let key = context.device.makeBuffer(
                length: headDim * f16, options: .storageModeShared),
            let scores = context.device.makeBuffer(
                length: max(1, capacity / compressRatio + 1)
                    * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let keep = context.device.makeBuffer(
                length: capacity, options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("QSA indexer scratch")
        }
        self.queryBuf = query
        self.keyBuf = key
        self.scoresBuf = scores
        self.keepBuf = keep
    }

    /// The most recent selection and the scores behind it, for A/B-ing two
    /// paths that should agree.
    /// The pooled block cache for one layer, post-norm and post-rope.
    func debugPooled(layer: Int, blocks: Int) -> [Float]? {
        guard let pool = pooled[layer] else { return nil }
        let ptr = pool.contents().bindMemory(
            to: Float16.self,
            capacity: blocks * headDim)
        return (0..<blocks * headDim).map { Float(ptr[$0]) }
    }

    /// The raw indexer keys for one layer, before norm and rope.
    func debugRawKeys(layer: Int, count: Int) -> [Float]? {
        guard let raw = rawKeys[layer] else { return nil }
        let ptr = raw.contents().bindMemory(
            to: Float16.self,
            capacity: count * headDim)
        return (0..<count * headDim).map { Float(ptr[$0]) }
    }

    func debugSnapshot(cells: Int, blocks: Int) -> (keep: [UInt8], scores: [Float]) {
        let k = keepBuf.contents().bindMemory(to: UInt8.self, capacity: cells)
        let sc = scoresBuf.contents().bindMemory(to: Float.self, capacity: blocks)
        return ((0..<cells).map { k[$0] }, (0..<blocks).map { sc[$0] })
    }

    /// The block-score scratch, so a test can drive the selection with known
    /// rankings instead of whatever the scoring kernel happens to produce.
    var scoresForTesting: MTLBuffer { scoresBuf }

    /// The selection buffer the attention reads, or nil when every visible
    /// key is kept and the mask would be a no-op.
    var keepMask: MTLBuffer { keepBuf }

    func reset() {
        rawKeys.removeAll()
        pooled.removeAll()
        storedCapacity = initialStoredCapacity
    }

    /// Grows every layer's key stores so they can hold `tokens` positions,
    /// copying what they hold. Doubles, so reaching a 1M ceiling from 262K
    /// pays two copies. Called where the K/V cache reserves, before anything
    /// is encoded for the new positions; buffers are fetched at use time
    /// (`layerBuffers`), so swapping them here is safe on the same terms as
    /// `KVCacheManager.reserve`.
    func reserve(tokens: Int) throws {
        let needed = min(max(tokens, 1), capacity)
        guard needed > storedCapacity else { return }
        var target = storedCapacity
        while target < needed { target *= 2 }
        target = min(target, capacity)
        let f16 = MemoryLayout<Float16>.stride
        for layer in rawKeys.keys.sorted() {
            guard let oldRaw = rawKeys[layer], let oldPool = pooled[layer] else { continue }
            guard
                let raw = ctx.device.makeBuffer(
                    length: target * headDim * f16, options: .storageModeShared),
                let pool = ctx.device.makeBuffer(
                    length: (target / compressRatio + 1) * headDim * f16,
                    options: .storageModeShared)
            else {
                throw MetalError.bufferAllocationFailed("QSA indexer layer \(layer)")
            }
            memcpy(raw.contents(), oldRaw.contents(), oldRaw.length)
            memcpy(pool.contents(), oldPool.contents(), oldPool.length)
            raw.label = oldRaw.label
            pool.label = oldPool.label
            rawKeys[layer] = raw
            pooled[layer] = pool
        }
        storedCapacity = target
    }

    // MARK: - Snapshot

    /// Layers holding state, in payload order.
    var snapshotLayers: [Int] { rawKeys.keys.sorted() }

    /// Per layer, in `snapshotLayers` order: the raw keys of positions
    /// `0..<position`, then the pooled blocks those positions touch (a partial
    /// tail block included). Everything past them is written before it is
    /// read, exactly as after `reset()`.
    func snapshotSegmentLengths(position: Int) -> [Int] {
        let f16 = MemoryLayout<Float16>.stride
        let blocks = (position + compressRatio - 1) / compressRatio
        return snapshotLayers.flatMap { _ in
            [position * headDim * f16, blocks * headDim * f16]
        }
    }

    /// Callers read only after the command buffers that wrote these keys have
    /// completed, as for the K/V cache.
    func appendSnapshotPayload(to payload: inout Data, position: Int) {
        let lengths = snapshotSegmentLengths(position: position)
        for (i, layer) in snapshotLayers.enumerated() {
            guard let raw = rawKeys[layer], let pool = pooled[layer] else { continue }
            payload.append(
                raw.contents().assumingMemoryBound(to: UInt8.self), count: lengths[2 * i])
            payload.append(
                pool.contents().assumingMemoryBound(to: UInt8.self), count: lengths[2 * i + 1])
        }
    }

    /// A branch point's share of the indexer at `position`: the pooled block
    /// that holds `position`, per layer. Raw keys and earlier blocks are only
    /// ever written past the point, so a rewind needs nothing else; this block
    /// is the one a branch's keys pool into while it is still partial. Read
    /// only after the command buffers that wrote it have completed.
    func branchTail(position: Int) -> [Int: Data] {
        let bytes = headDim * MemoryLayout<Float16>.stride
        let offset = position / compressRatio * bytes
        var tail: [Int: Data] = [:]
        for (layer, pool) in pooled {
            // Every layer in use is listed, so a restore can tell one first
            // used by the branch; a block past the buffer (never, at a valid
            // position) is listed empty.
            tail[layer] =
                offset + bytes <= pool.length
                ? Data(bytes: pool.contents().advanced(by: offset), count: bytes) : Data()
        }
        return tail
    }

    /// Puts back what `branchTail(position:)` saved. A layer first used after
    /// the point is dropped: everything it holds was written by the branch,
    /// and a later first use allocates it afresh, as after `reset()`.
    func restoreBranchTail(_ tail: [Int: Data], position: Int) {
        let bytes = headDim * MemoryLayout<Float16>.stride
        let offset = position / compressRatio * bytes
        for layer in Array(pooled.keys) where tail[layer] == nil {
            rawKeys[layer] = nil
            pooled[layer] = nil
        }
        for (layer, block) in tail {
            guard let pool = pooled[layer], block.count == bytes, offset + bytes <= pool.length
            else { continue }
            block.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(pool.contents().advanced(by: offset), base, bytes)
                }
            }
        }
    }

    /// Replaces all indexer state with a snapshot's. Throws on a layout that
    /// does not fit this indexer; the caller resets the runner on any throw.
    func restoreSnapshot(
        layers: [Int], segmentLengths: [Int], position: Int,
        bytes: UnsafeRawBufferPointer, offset: inout Int
    ) throws {
        guard position <= capacity else {
            throw InferenceStateSnapshotError.invalidPosition(position)
        }
        let f16 = MemoryLayout<Float16>.stride
        let blocks = (position + compressRatio - 1) / compressRatio
        let expected = layers.flatMap { _ in [position * headDim * f16, blocks * headDim * f16] }
        guard segmentLengths == expected else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        try reserve(tokens: position)
        for (i, layer) in layers.enumerated() {
            let buffers = try layerBuffers(layer)
            for (segment, destination) in [(2 * i, buffers.raw), (2 * i + 1, buffers.pooled)] {
                let length = segmentLengths[segment]
                guard offset + length <= bytes.count, length <= destination.length,
                    let base = bytes.baseAddress
                else { throw InferenceStateSnapshotError.invalidLayout }
                memcpy(destination.contents(), base.advanced(by: offset), length)
                offset += length
            }
        }
    }

    private func layerBuffers(_ layer: Int) throws -> (raw: MTLBuffer, pooled: MTLBuffer) {
        if let raw = rawKeys[layer], let pool = pooled[layer] {
            return (raw, pool)
        }
        // Sized to the stored capacity on a layer's first use: the whole
        // context up to 262,144 (about 84 MB a layer at the production
        // geometry, as before), then doubled by `reserve(tokens:)` past it.
        // At a 1M ceiling the full size would be 320 MB a layer, 3.2 GB across
        // Qwen 4's ten full-attention layers, for any prompt at all.
        let f16 = MemoryLayout<Float16>.stride
        guard
            let raw = ctx.device.makeBuffer(
                length: storedCapacity * headDim * f16, options: .storageModeShared),
            let pool = ctx.device.makeBuffer(
                length: (storedCapacity / compressRatio + 1) * headDim * f16,
                options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("QSA indexer layer \(layer)")
        }
        raw.label = "qsa.rawKeys.L\(layer)"
        pool.label = "qsa.pooled.L\(layer)"
        rawKeys[layer] = raw
        pooled[layer] = pool
        return (raw, pool)
    }

    /// Appends this token's raw indexer key and repools the block it lands
    /// in. `position` is the token's absolute position.
    func encodeAppendKey(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer, hiddenOffset: Int = 0,
        weights: Weights, layer: Int, position: Int,
        eps: Float
    ) throws {
        precondition(
            position < storedCapacity,
            "QSA indexer stores \(storedCapacity) exceeded at \(position); reserve first")
        let buffers = try layerBuffers(layer)
        let key = weights.keyProjection
        try gemv.encode(
            commandBuffer: commandBuffer,
            weights: key.buffer, weightsOffset: Int(key.offset),
            scales: key.buffer, scalesOffset: Int(key.scaleOffset),
            biases: key.buffer, biasesOffset: Int(key.biasOffset),
            x: hidden, xOffset: hiddenOffset,
            y: buffers.raw,
            yOffset: position * headDim * MemoryLayout<Float16>.stride,
            m: UInt32(headDim), n: UInt32(hiddenColumns(key)),
            isBF16: key.dtype == 1)

        // Repool the block this token joined. Members present is what the
        // mean divides by, so a tail block is not diluted by absent members.
        let block = position / compressRatio
        let first = block * compressRatio
        let count = position - first + 1
        try encodePool(
            commandBuffer: commandBuffer, buffers: buffers,
            block: block, first: first, count: count)
        try rms.encodeBF16W(
            commandBuffer: commandBuffer,
            x: buffers.pooled,
            xOffset: block * headDim * MemoryLayout<Float16>.stride,
            weight: weights.keyNorm.buffer,
            weightOffset: Int(weights.keyNorm.offset),
            out: buffers.pooled,
            outOffset: block * headDim * MemoryLayout<Float16>.stride,
            d: UInt32(headDim), eps: eps)
        try rope.encodeNeoxSubdim(
            commandBuffer: commandBuffer,
            data: buffers.pooled,
            dataOffset: block * headDim * MemoryLayout<Float16>.stride,
            position: UInt32(first),
            headDim: UInt32(headDim), numHeads: UInt32(1),
            rotaryDim: UInt32(headDim), theta: ropeTheta)
    }

    /// Columns of a `[rows, columns]` projection, from the recorded shape.
    private func hiddenColumns(_ view: TensorView) -> Int {
        Int(view.shape.1)
    }

    private func encodePool(
        commandBuffer: MTLCommandBuffer,
        buffers: (raw: MTLBuffer, pooled: MTLBuffer),
        block: Int, first: Int, count: Int
    ) throws {
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(poolPSO)
        enc.setBuffer(buffers.raw, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        var d = UInt32(headDim)
        var b = UInt32(block)
        var f = UInt32(first)
        var c = UInt32(count)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 5)
        let w = min(poolPSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(
            MTLSize(width: headDim, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.releaseEncoder()
    }

    /// The first block of a chunk may already hold members from the previous
    /// one, and the last may be ragged; repooling from
    /// `startPosition / compressRatio` through the end covers both without a
    /// special case for either.
    /// Repools every block a prefill chunk touched. The caller has already
    /// projected the chunk's raw keys into the cache at
    /// `rawKeyDestination(layer:startPosition:)`.
    func encodePoolPrefill(
        commandBuffer: MTLCommandBuffer,
        weights: Weights, layer: Int,
        startPosition: Int, tokens: Int,
        eps: Float
    ) throws {
        precondition(
            startPosition + tokens <= storedCapacity,
            "QSA indexer stores \(storedCapacity) exceeded at "
                + "\(startPosition + tokens); reserve first")
        let buffers = try layerBuffers(layer)
        let f16 = MemoryLayout<Float16>.stride
        let endPosition = startPosition + tokens
        let firstBlock = startPosition / compressRatio
        let lastBlock = (endPosition - 1) / compressRatio
        let blockCount = lastBlock - firstBlock + 1
        try encodePoolRange(
            commandBuffer: commandBuffer, buffers: buffers,
            firstBlock: firstBlock, blockCount: blockCount,
            visibleKeys: endPosition)
        try rms.encodeBF16WPerHead(
            commandBuffer: commandBuffer,
            x: buffers.pooled,
            xOffset: firstBlock * headDim * f16,
            weight: weights.keyNorm.buffer,
            weightOffset: Int(weights.keyNorm.offset),
            out: buffers.pooled,
            outOffset: firstBlock * headDim * f16,
            headDim: UInt32(headDim),
            numHeads: blockCount, eps: eps)
        try rope.encodeNeoxSubdimStrided(
            commandBuffer: commandBuffer,
            data: buffers.pooled,
            dataOffset: firstBlock * headDim * f16,
            position: UInt32(firstBlock * compressRatio),
            headDim: UInt32(headDim), numHeads: 1,
            rotaryDim: UInt32(headDim), numTokens: UInt32(blockCount),
            stride: UInt32(compressRatio), theta: ropeTheta)
    }

    /// The raw-key cache slice a prefill chunk's projection should write into.
    func rawKeyDestination(layer: Int, startPosition: Int) throws
        -> (buffer: MTLBuffer, offset: Int)
    {
        let buffers = try layerBuffers(layer)
        return (
            buffers.raw,
            startPosition * headDim * MemoryLayout<Float16>.stride
        )
    }

    private func encodePoolRange(
        commandBuffer: MTLCommandBuffer,
        buffers: (raw: MTLBuffer, pooled: MTLBuffer),
        firstBlock: Int, blockCount: Int,
        visibleKeys: Int
    ) throws {
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(poolRangePSO)
        enc.setBuffer(buffers.raw, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        var d = UInt32(headDim)
        var fb = UInt32(firstBlock)
        var bc = UInt32(blockCount)
        var r = UInt32(compressRatio)
        var n = UInt32(visibleKeys)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&fb, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&bc, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&r, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 6)
        let w = min(poolRangePSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(
            MTLSize(width: headDim * blockCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.releaseEncoder()
    }

    /// Scores every block against this token's indexer query.
    func encodeScores(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer, hiddenOffset: Int = 0,
        weights: Weights, layer: Int, position: Int,
        eps: Float
    ) throws {
        let buffers = try layerBuffers(layer)
        let query = weights.queryProjection
        try gemv.encode(
            commandBuffer: commandBuffer,
            weights: query.buffer, weightsOffset: Int(query.offset),
            scales: query.buffer, scalesOffset: Int(query.scaleOffset),
            biases: query.buffer, biasesOffset: Int(query.biasOffset),
            x: hidden, xOffset: hiddenOffset,
            y: queryBuf,
            m: UInt32(heads * headDim), n: UInt32(hiddenColumns(query)),
            isBF16: query.dtype == 1)
        try rms.encodeBF16WPerHead(
            commandBuffer: commandBuffer,
            x: queryBuf,
            weight: weights.queryNorm.buffer,
            weightOffset: Int(weights.queryNorm.offset),
            out: queryBuf,
            headDim: UInt32(headDim), numHeads: heads,
            eps: eps)
        try rope.encodeNeoxSubdim(
            commandBuffer: commandBuffer,
            data: queryBuf,
            position: UInt32(position),
            headDim: UInt32(headDim), numHeads: UInt32(heads),
            rotaryDim: UInt32(headDim), theta: ropeTheta)

        let blocks = position / compressRatio + 1
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(scorePSO)
        enc.setBuffer(queryBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        enc.setBuffer(scoresBuf, offset: 0, index: 2)
        var d = UInt32(headDim)
        var h = UInt32(heads)
        var b = UInt32(blocks)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&h, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 5)
        let w = min(scorePSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(
            MTLSize(width: blocks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.releaseEncoder()
    }

    /// Scores every block against every query in a prefill chunk.
    ///
    /// `blockInput` is the chunk's `[tokens, hidden]` block input; the query
    /// projection, its norm and its rope all run over the whole chunk, with
    /// the rope advancing one position per row.
    func encodeScoresPrefill(
        commandBuffer: MTLCommandBuffer,
        blockInput: MTLBuffer,
        weights: Weights, layer: Int,
        startPosition: Int, tokens: Int,
        eps: Float,
        project: (
            MTLCommandBuffer, TensorView, MTLBuffer,
            MTLBuffer, Int, Int, Int
        ) throws -> Void
    ) throws {
        let buffers = try layerBuffers(layer)
        let query = weights.queryProjection
        try growQueryScratch(rows: tokens)
        guard let queryRows = queryRowsBuf else {
            throw MetalError.bufferAllocationFailed("QSA query scratch")
        }
        try project(
            commandBuffer, query, blockInput, queryRows,
            heads * headDim, hiddenColumns(query), tokens)
        try rms.encodeBF16WPerHead(
            commandBuffer: commandBuffer,
            x: queryRows,
            weight: weights.queryNorm.buffer,
            weightOffset: Int(weights.queryNorm.offset),
            out: queryRows,
            headDim: UInt32(headDim),
            numHeads: heads * tokens, eps: eps)
        try rope.encodeNeoxSubdimStrided(
            commandBuffer: commandBuffer, data: queryRows,
            position: UInt32(startPosition),
            headDim: UInt32(headDim), numHeads: UInt32(heads),
            rotaryDim: UInt32(headDim), numTokens: UInt32(tokens),
            stride: 1, theta: ropeTheta)

        let blocks = (startPosition + tokens - 1) / compressRatio + 1
        try growScoreScratch(count: blocks * tokens)
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let matrixUnits = Self.prefillScoresOnMatrixUnits && headDim % 32 == 0
        enc.setComputePipelineState(matrixUnits ? scoreRowsMMAPSO : scoreRowsPSO)
        enc.setBuffer(queryRows, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        enc.setBuffer(scoresBuf, offset: 0, index: 2)
        var d = UInt32(headDim)
        var h = UInt32(heads)
        var b = UInt32(blocks)
        var t = UInt32(tokens)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&h, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&t, length: MemoryLayout<UInt32>.size, index: 6)
        if matrixUnits {
            // 32 queries x 32 blocks per threadgroup, 128 threads.
            enc.dispatchThreadgroups(
                MTLSize(width: (blocks + 31) / 32, height: (tokens + 31) / 32, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            let w = min(scoreRowsPSO.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(
                MTLSize(width: blocks * tokens, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        }
        enc.releaseEncoder()
        lastScoredBlocks = blocks
    }

    /// The chunk's selection, or nil when every query in the chunk is inside
    /// the dense-exact window. Carries both forms: the mask that existing
    /// callers and the activation dump read, and the compacted index list the
    /// attention kernel loops over.
    ///
    /// Every query gets the same treatment the decode path gives one: its own
    /// ragged tail forced in, then complete blocks by score until the cell
    /// budget runs out. A query inside the window keeps everything it can see.
    func selectKeysPrefill(
        startPosition: Int, tokens: Int,
        layer: Int = -1
    ) -> QSASelection? {
        let traceStart =
            ProcessInfo.processInfo.environment["EMONE_QSA_SELECT_TRACE"] == "1"
            ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0
        defer {
            if traceStart != 0 {
                let hostMillis = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) &- traceStart) / 1e6
                FileHandle.standardError.write(
                    Data(
                        String(
                            format:
                                "[qsa-select] layer=%d start=%d tokens=%d host_ms=%.3f\n",
                            layer, startPosition, tokens, hostMillis
                        ).utf8))
            }
        }
        let lastVisible = startPosition + tokens
        guard lastVisible > selectionWidth else { return nil }
        let stride = lastVisible
        guard (try? growKeepScratch(count: stride * tokens)) != nil else { return nil }
        // One index slot per key the budget can admit. The dense-window rows
        // keep `visible` keys, which is at most selectionWidth by the guard
        // above, so this width covers both branches.
        let indexWidth = selectionWidth
        guard (try? growCompactScratch(rows: tokens, width: indexWidth)) != nil,
            let indexBuf = keepIndexBuf, let countBuf = keepCountBuf
        else { return nil }
        let keep = keepBuf.contents().bindMemory(
            to: UInt8.self,
            capacity: stride * tokens)
        let indices = indexBuf.contents().bindMemory(
            to: UInt32.self,
            capacity: tokens * indexWidth)
        let counts = countBuf.contents().bindMemory(to: UInt32.self, capacity: tokens)
        let scores = scoresBuf.contents().bindMemory(
            to: Float.self, capacity: lastScoredBlocks * tokens)
        Self.selectPrefillRows(
            PrefillSelectionGeometry(
                startPosition: startPosition, tokens: tokens, stride: stride,
                indexWidth: indexWidth, selectionWidth: selectionWidth,
                compressRatio: compressRatio, scoredBlocks: lastScoredBlocks),
            keep: keep, indices: indices, counts: counts, scores: scores)
        return QSASelection(
            mask: keepBuf, maskStride: stride,
            indices: indexBuf, indexStride: indexWidth,
            counts: countBuf)
    }

    /// One prefill chunk's selection shape, for `selectPrefillRows`.
    struct PrefillSelectionGeometry: Sendable {
        let startPosition: Int
        let tokens: Int
        /// Mask bytes per row: the chunk's last visible key count.
        let stride: Int
        let indexWidth: Int
        let selectionWidth: Int
        let compressRatio: Int
        /// Scores per row in the scores buffer.
        let scoredBlocks: Int
    }

    /// Every row of a prefill chunk's selection, rows in parallel.
    ///
    /// Each row is independent -- it reads its own scores and writes only its
    /// own mask row, index row and count -- and the per-row work is a full
    /// sort of the row's block scores, so a chunk at 8-16K context spent ~40 s
    /// of a 16.9K-token prefill here on one core (M1 Max). `concurrent: false`
    /// is the same work in row order, for the test that holds them equal.
    static func selectPrefillRows(
        _ g: PrefillSelectionGeometry,
        keep: UnsafeMutablePointer<UInt8>,
        indices: UnsafeMutablePointer<UInt32>,
        counts: UnsafeMutablePointer<UInt32>,
        scores: UnsafePointer<Float>,
        concurrent: Bool = true
    ) {
        guard concurrent, g.tokens > 1 else {
            for row in 0..<g.tokens {
                selectPrefillRow(
                    row, g, keep: keep, indices: indices, counts: counts, scores: scores)
            }
            return
        }
        // `concurrentPerform` returns only after every iteration has finished,
        // so the buffers outlive the closure; rows write disjoint ranges.
        nonisolated(unsafe) let keepRows = keep
        nonisolated(unsafe) let indexRows = indices
        nonisolated(unsafe) let countRows = counts
        nonisolated(unsafe) let scoreRows = scores
        DispatchQueue.concurrentPerform(iterations: g.tokens) { row in
            selectPrefillRow(
                row, g, keep: keepRows, indices: indexRows, counts: countRows,
                scores: scoreRows)
        }
    }

    /// One query row: its own ragged tail forced in, then complete blocks by
    /// score (descending, lower index first on a tie) until the cell budget
    /// runs out; inside the window, everything it can see.
    private static func selectPrefillRow(
        _ row: Int, _ g: PrefillSelectionGeometry,
        keep: UnsafeMutablePointer<UInt8>,
        indices: UnsafeMutablePointer<UInt32>,
        counts: UnsafeMutablePointer<UInt32>,
        scores: UnsafePointer<Float>
    ) {
        let visible = g.startPosition + row + 1
        let base = row * g.stride
        memset(keep + base, 0, g.stride)
        if visible <= g.selectionWidth {
            memset(keep + base, 1, visible)
            let out = indices + row * g.indexWidth
            for key in 0..<visible { out[key] = UInt32(key) }
            counts[row] = UInt32(visible)
            return
        }
        let completeCells = (visible / g.compressRatio) * g.compressRatio
        for cell in completeCells..<visible { keep[base + cell] = 1 }
        var remaining = g.selectionWidth - (visible - completeCells)
        guard remaining > 0 else { return }
        let blocks = completeCells / g.compressRatio
        let rowScores = scores + row * g.scoredBlocks
        let ranked = (0..<blocks).sorted {
            rowScores[$0] == rowScores[$1]
                ? $0 < $1 : rowScores[$0] > rowScores[$1]
        }
        for block in ranked {
            if remaining <= 0 { break }
            let take = min(g.compressRatio, remaining)
            let cellBase = base + block * g.compressRatio
            for offset in 0..<take { keep[cellBase + offset] = 1 }
            remaining -= take
        }
        // Compact ascending. Scanning the row once here is O(visible) on
        // the host and replaces the same scan done once per query *per
        // head* on the GPU; ascending order also keeps the K/V reads
        // sequential, which a score-ordered list would not.
        var written = 0
        let out = indices + row * g.indexWidth
        for key in 0..<visible where keep[base + key] != 0 {
            if written == g.indexWidth { break }
            out[written] = UInt32(key)
            written += 1
        }
        counts[row] = UInt32(written)
    }

    private func growQueryScratch(rows: Int) throws {
        let needed = rows * heads * headDim * MemoryLayout<Float16>.stride
        if let existing = queryRowsBuf, existing.length >= needed { return }
        guard
            let made = ctx.device.makeBuffer(
                length: needed,
                options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk queries")
        }
        made.label = "qsa.chunkQueries"
        queryRowsBuf = made
    }

    private func growScoreScratch(count: Int) throws {
        let needed = count * MemoryLayout<Float>.stride
        if scoresBuf.length >= needed { return }
        guard
            let made = ctx.device.makeBuffer(
                length: needed,
                options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk scores")
        }
        made.label = "qsa.scores"
        scoresBuf = made
    }

    private func growCompactScratch(rows: Int, width: Int) throws {
        let idxBytes = rows * width * MemoryLayout<UInt32>.stride
        let cntBytes = rows * MemoryLayout<UInt32>.stride
        if (keepIndexBuf?.length ?? 0) < idxBytes {
            guard
                let made = ctx.device.makeBuffer(
                    length: idxBytes,
                    options: .storageModeShared)
            else {
                throw MetalError.bufferAllocationFailed("QSA selection indices")
            }
            made.label = "qsa.keep.indices"
            keepIndexBuf = made
        }
        if (keepCountBuf?.length ?? 0) < cntBytes {
            guard
                let made = ctx.device.makeBuffer(
                    length: cntBytes,
                    options: .storageModeShared)
            else {
                throw MetalError.bufferAllocationFailed("QSA selection counts")
            }
            made.label = "qsa.keep.counts"
            keepCountBuf = made
        }
    }

    private func growKeepScratch(count: Int) throws {
        if keepBuf.length >= count { return }
        guard
            let made = ctx.device.makeBuffer(
                length: count,
                options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk selection")
        }
        made.label = "qsa.keep"
        keepBuf = made
    }

    /// Turns the scored blocks into the per-key selection the attention reads.
    ///
    /// The scores have to be on the host for this: the ordering is
    /// (score descending, index ascending) over cells, every cell in a block
    /// shares its block's score, and the budget can cut a block in half. A
    /// GPU top-k that reproduces that tie-break exactly is the obvious next
    /// step; this is the version that is clearly correct.
    ///
    /// Returns nil when everything visible is kept, so the caller can skip
    /// the mask entirely rather than binding an all-ones buffer.
    func selectKeys(visibleKeys: Int) -> MTLBuffer? {
        guard visibleKeys > selectionWidth else { return nil }
        let keep = keepBuf.contents().bindMemory(to: UInt8.self, capacity: capacity)
        memset(keep, 0, visibleKeys)

        // The ragged tail of the query's own block is always kept: the
        // reference biases it above every score rather than ranking it.
        let completeCells = (visibleKeys / compressRatio) * compressRatio
        for cell in completeCells..<visibleKeys { keep[cell] = 1 }
        var remaining = selectionWidth - (visibleKeys - completeCells)
        guard remaining > 0 else { return keepBuf }

        let blocks = completeCells / compressRatio
        let scores = scoresBuf.contents().bindMemory(
            to: Float.self,
            capacity: blocks + 1)
        // Descending score, ties to the lower block index -- which is what
        // the reference's stable cell ordering reduces to, because every cell
        // in a block carries the same score.
        let ranked = (0..<blocks).sorted {
            scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1]
        }
        for block in ranked {
            if remaining <= 0 { break }
            let take = min(compressRatio, remaining)
            let base = block * compressRatio
            for offset in 0..<take { keep[base + offset] = 1 }
            remaining -= take
        }
        return keepBuf
    }

    var canSelectOnGPU: Bool { selectPSO != nil }

    /// `selectKeys` on the GPU, riding `commandBuffer` after `encodeScores`:
    /// same mask, no readback. Returns nil inside the dense window, exactly
    /// where `selectKeys` does.
    func encodeSelectKeys(commandBuffer: MTLCommandBuffer, visibleKeys: Int) throws -> MTLBuffer? {
        guard visibleKeys > selectionWidth else { return nil }
        guard let pso = selectPSO else { throw MetalError.commandEncoderFailed }
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(scoresBuf, offset: 0, index: 0)
        enc.setBuffer(keepBuf, offset: 0, index: 1)
        var v = UInt32(visibleKeys)
        var r = UInt32(compressRatio)
        var w = UInt32(selectionWidth)
        enc.setBytes(&v, length: 4, index: 2)
        enc.setBytes(&r, length: 4, index: 3)
        enc.setBytes(&w, length: 4, index: 4)
        let threads = min(pso.maxTotalThreadsPerThreadgroup, 1024)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.releaseEncoder()
        return keepBuf
    }

    var canSelectPrefillOnGPU: Bool { selectPrefillPSO != nil }

    /// `selectKeysPrefill` on the GPU, riding `commandBuffer` after
    /// `encodeScoresPrefill`: the same mask (rows of `startPosition + tokens`
    /// bytes), no readback and no host wait. Only the mask: see
    /// `QSASelection`. Nil inside the dense window, exactly where the host
    /// selection is.
    func encodeSelectPrefill(
        commandBuffer: MTLCommandBuffer, startPosition: Int, tokens: Int
    ) throws -> QSASelection? {
        let lastVisible = startPosition + tokens
        guard lastVisible > selectionWidth else { return nil }
        guard let pso = selectPrefillPSO else { throw MetalError.commandEncoderFailed }
        try growKeepScratch(count: lastVisible * tokens)
        guard let enc = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(scoresBuf, offset: 0, index: 0)
        enc.setBuffer(keepBuf, offset: 0, index: 1)
        var start = UInt32(startPosition)
        var r = UInt32(compressRatio)
        var w = UInt32(selectionWidth)
        var scored = UInt32(lastScoredBlocks)
        var stride = UInt32(lastVisible)
        enc.setBytes(&start, length: 4, index: 2)
        enc.setBytes(&r, length: 4, index: 3)
        enc.setBytes(&w, length: 4, index: 4)
        enc.setBytes(&scored, length: 4, index: 5)
        enc.setBytes(&stride, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(pso.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1))
        enc.releaseEncoder()
        return QSASelection(
            mask: keepBuf, maskStride: lastVisible,
            indices: nil, indexStride: 0, counts: nil)
    }

    /// The keep mask's first `count` bytes, for the verify mode.
    func keepMaskBytes(count: Int) -> [UInt8] {
        let p = keepBuf.contents().bindMemory(to: UInt8.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }

}
