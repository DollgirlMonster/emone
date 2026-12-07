import Foundation
import Metal

/// How a family moves data between the residual stream and a sublayer.
///
/// The Qwen3.5-MoE families use plain pre-norm: normalize the residual into a
/// block's input, add the block's output back. Every layer does this twice,
/// once around attention and once around the MLP.
///
/// Qwen3.8-Flash-Next replaces both halves. Its residual is four parallel
/// 2560-wide streams, read through a learned gate that collapses them to one
/// vector and written through another that injects the block's output into
/// every stream with its own weight (`HyperConnection`). The shape of the
/// layer loop is unchanged — still normalize-in, combine-out — so the
/// difference belongs at this seam rather than branching the loop.
///
/// These four call sites are the entire coupling. Keeping them in one file
/// means adding the new family's behaviour touches this file and not the
/// decode or prefill bodies, matching how `TensorSchema` isolates naming.
/// Which sublayer a residual entry/exit pair brackets. A hyper-connection
/// family has separate gate weights for each; a pre-norm family ignores it.
enum ResidualSublayer {
    case attention
    case mlp
}

extension RealForwardRunner {
    /// Residual streams this model carries. One for pre-norm families; the
    /// hyper-connection families carry `hc_count`.
    var residualStreamCount: Int {
        cfg.hyperConnections.enabled ? cfg.hyperConnections.count : 1
    }

    /// Width of the residual buffer in elements.
    var residualWidth: Int { cfg.hiddenSize * residualStreamCount }

    func gateWeightsPublic(_ view: TensorView) -> HyperConnection.Weights {
        gateWeights(view)
    }

    private func gateWeights(_ view: TensorView) -> HyperConnection.Weights {
        HyperConnection.Weights(
            weights: view.buffer,
            weightsOffset: Int(view.offset),
            scales: view.buffer,
            scalesOffset: Int(view.scaleOffset),
            biases: view.buffer,
            biasesOffset: Int(view.biasOffset),
            // dtype 1 is BF16; a promoted tensor carries no
            // scales or biases and must not be unpacked.
            isBF16: view.dtype == 1)
    }

    /// Fused hyper-connection gates. Default off until the golden has proven
    /// the fused kernels bit-identical; EMONE_HC_FUSED=1 turns them on.
    var hcFusedEnabled: Bool { profile.hcFused }

    /// Residual -> block input, for one decode token.
    func encodeResidualEntryDecode(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer,
        norm: TensorView,
        out: MTLBuffer,
        sublayer: ResidualSublayer,
        layer: Int,
        eps: Float
    ) throws {
        if let hc = hyperConnection {
            let down =
                sublayer == .attention
                ? try model.hcAttnMixDown(layer: layer)
                : try model.hcMlpMixDown(layer: layer)
            let up =
                sublayer == .attention
                ? try model.hcAttnMixUp(layer: layer)
                : try model.hcMlpMixUp(layer: layer)
            if !ablated("hcread") {
                let dw = gateWeights(down)
                let uw = gateWeights(up)
                if hcFusedEnabled, hc.canFuseRead(down: dw, up: uw) {
                    try hc.encodeReadFused(
                        commandBuffer: commandBuffer,
                        streamsBuffer: hidden,
                        hcNorm: norm.buffer,
                        hcNormOffset: Int(norm.offset),
                        down: dw, up: uw,
                        blockInput: out, eps: eps)
                } else {
                    try hc.encodeRead(
                        commandBuffer: commandBuffer,
                        streamsBuffer: hidden,
                        hcNorm: norm.buffer,
                        hcNormOffset: Int(norm.offset),
                        down: dw, up: uw,
                        blockInput: out, eps: eps)
                }
            }
            return
        }
        if !ablated("norm") {
            try rms.encodeBF16W(
                commandBuffer: commandBuffer,
                x: hidden,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: out,
                d: UInt32(cfg.hiddenSize), eps: eps)
        }
    }

    /// Block output -> residual, for one decode token.
    ///
    /// Consumes the `normed` the matching entry left inside the
    /// `HyperConnection`, so the two must bracket exactly one block on the
    /// same command buffer.
    func encodeResidualExitDecode(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer,
        delta: MTLBuffer,
        sublayer: ResidualSublayer,
        layer: Int
    ) throws {
        if let hc = hyperConnection {
            let inject =
                sublayer == .attention
                ? try model.hcAttnInject(layer: layer)
                : try model.hcMlpInject(layer: layer)
            let iw = gateWeights(inject)
            if hcFusedEnabled, hc.canFuseWrite(inject: iw) {
                try hc.encodeWriteFused(
                    commandBuffer: commandBuffer,
                    streamsBuffer: hidden,
                    inject: iw,
                    blockOut: delta)
            } else {
                try hc.encodeWrite(
                    commandBuffer: commandBuffer,
                    streamsBuffer: hidden,
                    inject: iw,
                    blockOut: delta)
            }
            return
        }
        try requireElementwise().encodeResidualAdd(
            commandBuffer: commandBuffer,
            hidden: hidden,
            delta: delta,
            count: cfg.hiddenSize)
    }

    /// The batched projection the hyper-connection gates hand their GEMMs to.
    /// Routing them through the runner's own prefill dispatch keeps one
    /// policy for which kernel serves which shape.
    var prefillGateProjection: HyperConnection.BatchedProjection {
        { [self] commandBuffer, weights, x, y, rows, columns, tokens in
            // A promoted gate has no scales or biases, so the batched QMM
            // cannot read it. One GEMV per row instead; block_inject is four
            // rows, so there is little batching to lose.
            if weights.isBF16 {
                let halfBytes = MemoryLayout<Float16>.stride
                for row in 0..<tokens {
                    try bf16Projection.encode(
                        commandBuffer: commandBuffer,
                        weights: weights.weights,
                        weightsOffset: weights.weightsOffset,
                        x: x, xOffset: row * columns * halfBytes,
                        y: y, yOffset: row * rows * halfBytes,
                        m: UInt32(rows), n: UInt32(columns))
                }
                return
            }
            try encodePrefillBatchedProjection(
                commandBuffer: commandBuffer,
                weights: weights.weights,
                weightsOffset: weights.weightsOffset,
                scales: weights.scales,
                scalesOffset: weights.scalesOffset,
                biases: weights.biases,
                biasesOffset: weights.biasesOffset,
                x: x, y: y,
                tokens: tokens, rows: rows, columns: columns)
        }
    }

    /// Residual -> block input, for a prefill chunk of `tokens` rows.
    func encodeResidualEntryPrefill(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer,
        norm: TensorView,
        out: MTLBuffer,
        sublayer: ResidualSublayer,
        layer: Int,
        tokens: Int,
        eps: Float
    ) throws {
        if let hc = hyperConnection {
            let down =
                sublayer == .attention
                ? try model.hcAttnMixDown(layer: layer)
                : try model.hcMlpMixDown(layer: layer)
            let up =
                sublayer == .attention
                ? try model.hcAttnMixUp(layer: layer)
                : try model.hcMlpMixUp(layer: layer)
            try hc.encodeReadRows(
                commandBuffer: commandBuffer,
                streamsBuffer: hidden,
                hcNorm: norm.buffer,
                hcNormOffset: Int(norm.offset),
                down: gateWeightsPublic(down),
                up: gateWeightsPublic(up),
                blockInput: out,
                tokens: tokens, eps: eps,
                project: prefillGateProjection)
            return
        }
        try prefillRMS.encodeBF16W(
            commandBuffer: commandBuffer,
            x: hidden,
            weight: norm.buffer,
            weightOffset: Int(norm.offset),
            out: out,
            t: UInt32(tokens),
            d: UInt32(cfg.hiddenSize),
            eps: eps)
    }

    /// Block output -> residual, for a prefill chunk of `tokens` rows.
    func encodeResidualExitPrefill(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer,
        delta: MTLBuffer,
        sublayer: ResidualSublayer,
        layer: Int,
        tokens: Int
    ) throws {
        if let hc = hyperConnection {
            let inject =
                sublayer == .attention
                ? try model.hcAttnInject(layer: layer)
                : try model.hcMlpInject(layer: layer)
            try hc.encodeWriteRows(
                commandBuffer: commandBuffer,
                streamsBuffer: hidden,
                inject: gateWeightsPublic(inject),
                blockOut: delta,
                tokens: tokens,
                project: prefillGateProjection)
            return
        }
        try requireElementwise().encodeResidualAdd(
            commandBuffer: commandBuffer,
            hidden: hidden,
            delta: delta,
            count: tokens * cfg.hiddenSize)
    }
}

// MARK: - QSA sparse attention

extension RealForwardRunner {
    /// The indexer's weights for one full-attention layer.
    func indexerWeights(layer: Int) throws -> QSAIndexer.Weights {
        QSAIndexer.Weights(
            queryProjection: try model.indexerQProj(layer: layer),
            keyProjection: try model.indexerKProj(layer: layer),
            queryNorm: try model.indexerQNorm(layer: layer),
            keyNorm: try model.indexerKNorm(layer: layer))
    }

    /// Whether this layer needs the indexer to choose keys for this query.
    /// Below the dense-exact window every visible key is kept anyway, so the
    /// selection is skipped rather than computed and thrown away.
    func qsaSelectionNeeded(layer: Int, position: Int) -> Bool {
        guard qsaIndexer != nil, cfg.fullAttentionLayerMask[layer] == 1,
            let exactness = qsaExactness
        else { return false }
        return !exactness.isDenseExact(visibleKeys: position + 1)
    }

    /// Runs the residual entry and the indexer for one full-attention layer,
    /// returning the selection the attention should honour.
    ///
    /// This is synchronous, and deliberately so: turning block scores into a
    /// per-key selection reproduces an ordering (score descending, index
    /// ascending, with the cell budget able to cut a block in half) that is
    /// clear on the host and fiddly on the GPU. The sync costs one barrier on
    /// the twelve full-attention layers, against a decode step that is bound
    /// by expert I/O; doing the selection on the GPU is the optimization, and
    /// it should be made against this as the reference.
    /// Decode key selection on the GPU (qsa_select_decode) instead of a
    /// CPU sort behind a command-buffer round trip per full-attention layer.
    /// Off until verified: EMONE_QSA_GPU_SELECT=1 turns it on, =verify runs
    /// both and reports any mask difference.
    var qsaGPUSelectEnabled: Bool { profile.qsaGPUSelect }
    static let qsaSelectVerifyFlag =
        ProcessInfo.processInfo.environment["EMONE_QSA_GPU_SELECT"] == "verify"
    var qsaSelectVerify: Bool { Self.qsaSelectVerifyFlag }

    func encodeQSAEntryAndSelect(
        passthrough: inout MTLCommandBuffer,
        hidden: MTLBuffer,
        norm: TensorView,
        out: MTLBuffer,
        layer: Int,
        position: Int,
        eps: Float
    ) throws -> MTLBuffer? {
        guard let indexer = qsaIndexer else { return nil }
        let weights = try indexerWeights(layer: layer)
        let selecting = qsaSelectionNeeded(layer: layer, position: position)
        guard selecting else {
            // Inside the window nothing is selected, so there is nothing to
            // read back and no reason to break the pipeline: the entry and
            // the key append ride the layer's own command buffer.
            try encodeResidualEntryDecode(
                commandBuffer: passthrough,
                hidden: hidden, norm: norm, out: out,
                sublayer: .attention, layer: layer,
                eps: eps)
            try indexer.encodeAppendKey(
                commandBuffer: passthrough, hidden: out,
                weights: weights, layer: layer,
                position: position, eps: eps)
            return nil
        }
        let gpuSelect =
            qsaGPUSelectEnabled && indexer.canSelectOnGPU
            && activationDumpDirectory == nil
        if gpuSelect && !qsaSelectVerify {
            // Everything rides the layer's own command buffer: entry, key
            // append, scores, and the selection itself. No readback.
            try encodeResidualEntryDecode(
                commandBuffer: passthrough, hidden: hidden,
                norm: norm, out: out,
                sublayer: .attention, layer: layer,
                eps: eps)
            try indexer.encodeAppendKey(
                commandBuffer: passthrough, hidden: out,
                weights: weights, layer: layer,
                position: position, eps: eps)
            try rotate(&passthrough, role: "qsa.entry_append")
            try indexer.encodeScores(
                commandBuffer: passthrough, hidden: out,
                weights: weights, layer: layer,
                position: position, eps: eps)
            try rotate(&passthrough, role: "qsa.scores")
            let mask = try indexer.encodeSelectKeys(
                commandBuffer: passthrough,
                visibleKeys: position + 1)
            try rotate(&passthrough, role: "qsa.select")
            return mask
        }
        guard
            try runSync({ cb in
                try encodeResidualEntryDecode(
                    commandBuffer: cb, hidden: hidden,
                    norm: norm, out: out,
                    sublayer: .attention, layer: layer,
                    eps: eps)
                // The key is cached at every position, in or out of the window:
                // crossing the boundary later must not find holes behind it.
                try indexer.encodeAppendKey(
                    commandBuffer: cb, hidden: out,
                    weights: weights, layer: layer,
                    position: position, eps: eps)
                try indexer.encodeScores(
                    commandBuffer: cb, hidden: out,
                    weights: weights, layer: layer,
                    position: position, eps: eps)
                if gpuSelect {
                    _ = try indexer.encodeSelectKeys(
                        commandBuffer: cb,
                        visibleKeys: position + 1)
                }
            }) != nil
        else {
            throw ModelError.residentBufferWrapFailed
        }
        if gpuSelect {
            // Verify mode: the GPU mask is captured, the CPU reference then
            // overwrites the buffer and decides the attention; any difference
            // is reported per (layer, position).
            let gpuMask = indexer.keepMaskBytes(count: position + 1)
            let mask = indexer.selectKeys(visibleKeys: position + 1)
            let cpuMask = indexer.keepMaskBytes(count: position + 1)
            if gpuMask != cpuMask {
                let diff = zip(gpuMask, cpuMask).enumerated().filter {
                    $0.element.0 != $0.element.1
                }
                FileHandle.standardError.write(
                    Data(
                        "Emone qsa_select_verify MISMATCH layer=\(layer) position=\(position) cells=\(diff.count) first=\(diff.prefix(4).map { $0.offset })\n"
                            .utf8))
            } else if position % 64 == 0 {
                FileHandle.standardError.write(
                    Data(
                        "Emone qsa_select_verify ok layer=\(layer) position=\(position)\n".utf8)
                )
            }
            return mask
        }
        let mask = indexer.selectKeys(visibleKeys: position + 1)
        if layer == Self.qsaSnapshotLayer {
            dumpQSASnapshot(layer: layer, visibleKeys: position + 1)
        }
        return mask
    }

    /// The same snapshot from the chunked path, taken from its last row.
    func dumpQSAChunkSnapshot(
        selection: QSASelection,
        lastVisible: Int, rows: Int
    ) {
        guard let directory = activationDumpDirectory,
            let indexer = qsaIndexer
        else { return }
        let base = (rows - 1) * selection.maskStride
        let keep = selection.mask.contents()
            .bindMemory(to: UInt8.self, capacity: base + lastVisible)
        let bytes = (0..<lastVisible).map { keep[base + $0] }
        try? Data(bytes).write(
            to: directory.appendingPathComponent("qsa_keep.bin"))
        let blocks = (lastVisible - 1) / indexer.compressRatio + 1
        let scores = indexer.debugSnapshot(
            cells: 1, blocks: indexer.scoredBlocksPerRow * rows
        ).scores
        let row = Array(
            scores[
                (rows - 1) * indexer.scoredBlocksPerRow..<(rows - 1) * indexer.scoredBlocksPerRow
                    + blocks])
        row.withUnsafeBufferPointer {
            try? Data(buffer: $0).write(
                to: directory.appendingPathComponent("qsa_scores.f32"))
        }
        writeQSACaches(
            directory: directory, indexer: indexer,
            visibleKeys: lastVisible, blocks: blocks)
    }

    /// Writes the indexer's scores and selection for the newest query, so the
    /// decode and prefill paths can be compared as numbers.
    ///
    /// Only the first full-attention layer is snapshotted, and that is the
    /// point: later layers see inputs that have already drifted, so a
    /// disagreement there says nothing about whether the two paths select the
    /// same way. At the first one they have the same input, and any
    /// difference is the selection's own.
    func dumpQSASnapshot(layer: Int, visibleKeys: Int) {
        guard let directory = activationDumpDirectory,
            let indexer = qsaIndexer
        else { return }
        let blocks = (visibleKeys - 1) / indexer.compressRatio + 1
        let snapshot = indexer.debugSnapshot(cells: visibleKeys, blocks: blocks)
        try? Data(snapshot.keep).write(
            to: directory.appendingPathComponent("qsa_keep.bin"))
        snapshot.scores.withUnsafeBufferPointer {
            try? Data(buffer: $0).write(
                to: directory.appendingPathComponent("qsa_scores.f32"))
        }
        writeQSACaches(
            directory: directory, indexer: indexer,
            visibleKeys: visibleKeys, blocks: blocks)
    }

    private func writeQSACaches(
        directory: URL, indexer: QSAIndexer,
        visibleKeys: Int, blocks: Int
    ) {
        if let pooled = indexer.debugPooled(
            layer: Self.qsaSnapshotLayer,
            blocks: blocks)
        {
            pooled.withUnsafeBufferPointer {
                try? Data(buffer: $0).write(
                    to: directory.appendingPathComponent("qsa_pooled.f32"))
            }
        }
        if let raw = indexer.debugRawKeys(
            layer: Self.qsaSnapshotLayer,
            count: visibleKeys)
        {
            raw.withUnsafeBufferPointer {
                try? Data(buffer: $0).write(
                    to: directory.appendingPathComponent("qsa_raw.f32"))
            }
        }
    }
}

/// Fills the indexer's caches for a prefill chunk, so decode can cross the
/// dense-exact boundary later without finding holes behind it.
extension RealForwardRunner {
    func encodeQSAPrefill(
        cb: inout MTLCommandBuffer,
        blockInput: MTLBuffer,
        layer: Int, startPosition: Int, tokens: Int,
        eps: Float,
        gpuSelect: Bool = false
    ) throws -> QSASelection? {
        guard let indexer = qsaIndexer,
            cfg.fullAttentionLayerMask[layer] == 1
        else { return nil }
        let commandBuffer = cb
        let weights = try indexerWeights(layer: layer)
        let destination = try indexer.rawKeyDestination(
            layer: layer, startPosition: startPosition)
        let key = weights.keyProjection
        // A promoted projection has no scales or biases, and the quantized QMM
        // cannot read one: it would take the first k bytes of each 2k-byte bf16
        // row as 8-bit codes and multiply by scales read from offset 0.
        // `prepare_qwen38.py` promotes index_q_proj and index_k_proj exactly
        // that way for an 8-bit build, and decode already branches on dtype.
        // One GEMV per row, the same shape the hyper-connection prefill
        // projections use.
        if key.dtype == 1 {
            let half = MemoryLayout<Float16>.stride
            let columns = Int(key.shape.1)
            let rows = indexer.headDim
            for row in 0..<tokens {
                try bf16Projection.encode(
                    commandBuffer: commandBuffer,
                    weights: key.buffer, weightsOffset: Int(key.offset),
                    x: blockInput, xOffset: row * columns * half,
                    y: destination.buffer,
                    yOffset: destination.offset + row * rows * half,
                    m: UInt32(rows), n: UInt32(columns))
            }
        } else {
            try encodePrefillBatchedProjection(
                commandBuffer: commandBuffer,
                weights: key.buffer,
                weightsOffset: Int(key.offset),
                scales: key.buffer,
                scalesOffset: Int(key.scaleOffset),
                biases: key.buffer,
                biasesOffset: Int(key.biasOffset),
                x: blockInput,
                y: destination.buffer,
                yOffset: destination.offset,
                tokens: tokens, rows: indexer.headDim, columns: Int(key.shape.1))
        }
        try indexer.encodePoolPrefill(
            commandBuffer: commandBuffer,
            weights: weights, layer: layer,
            startPosition: startPosition,
            tokens: tokens, eps: eps)

        // Nothing to choose while the chunk's longest query still sees
        // everything, so no scoring pass and no barrier.
        guard let exactness = qsaExactness,
            !exactness.isDenseExact(visibleKeys: startPosition + tokens)
        else { return nil }

        try indexer.encodeScoresPrefill(
            commandBuffer: commandBuffer, blockInput: blockInput,
            weights: weights, layer: layer,
            startPosition: startPosition, tokens: tokens, eps: eps,
            project: { cb, view, x, y, rows, columns, count in
                // Same promoted-projection branch as the key path above.
                if view.dtype == 1 {
                    let half = MemoryLayout<Float16>.stride
                    for row in 0..<count {
                        try self.bf16Projection.encode(
                            commandBuffer: cb,
                            weights: view.buffer, weightsOffset: Int(view.offset),
                            x: x, xOffset: row * columns * half,
                            y: y, yOffset: row * rows * half,
                            m: UInt32(rows), n: UInt32(columns))
                    }
                    return
                }
                try self.encodePrefillBatchedProjection(
                    commandBuffer: cb,
                    weights: view.buffer,
                    weightsOffset: Int(view.offset),
                    scales: view.buffer,
                    scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer,
                    biasesOffset: Int(view.biasOffset),
                    x: x, y: y,
                    tokens: count, rows: rows, columns: columns)
            })
        // On the GPU the selection rides the same command buffer: no barrier.
        if gpuSelect, indexer.canSelectPrefillOnGPU {
            return try indexer.encodeSelectPrefill(
                commandBuffer: commandBuffer, startPosition: startPosition, tokens: tokens)
        }
        // The selection is a host computation over the scores, so the chunk's
        // command buffer has to land first. The same barrier the routed MoE
        // already takes for its route readback, one layer earlier.
        commandBuffer.commitEncoded()
        try waitForCompletion(commandBuffer)
        recordKernelGPU(role: "prefill_qsa_index", commandBuffer)
        guard let next = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb = next
        let selection = indexer.selectKeysPrefill(
            startPosition: startPosition,
            tokens: tokens,
            layer: layer)
        // The chunk's last row is the one a sequential run's final decode
        // step also produces, so it is the comparable one.
        if activationDumpDirectory != nil, layer == Self.qsaSnapshotLayer,
            let selection
        {
            dumpQSAChunkSnapshot(
                selection: selection,
                lastVisible: startPosition + tokens,
                rows: tokens)
        }
        return selection
    }
}

// MARK: - PLE n-gram block

extension RealForwardRunner {
    /// Reads this token's n-gram rows off storage into the block's input.
    ///
    /// A no-op for families without PLE. The gather is 16 rows of 320 bytes —
    /// 5 KiB — which is three orders of magnitude under one token's routed
    /// expert traffic, so it is done inline rather than scheduled; the 16
    /// reads go out together, not one round trip each.
    func gatherPLERows(token: Int32) throws {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return }
        let rows = advancePLEContext(token: token, hash: hash)
        try table.gatherConcurrently(rows: rows, into: ple.embedding.contents())
    }

    /// Start the decode gather before the embedding instead of after it, and
    /// join it where the synchronous gather used to run. The same rows land
    /// in the same buffer; only the wait moves. `EMONE_PLE_GATHER_OVERLAP=0`
    /// restores the synchronous gather.
    ///
    /// The 16 rows are drive-bound (~0.78 ms in parallel even from a reader
    /// pool kept alive; 4.1 ms one at a time), so hiding them is the only
    /// lever. Qwen4-35B-A3B 4-bit, M1 Max, interleaved off/on/off/on server
    /// runs (2026-12-07): the wait 0.90 -> 0.47 ms a token, short-prompt
    /// decode 41.2 -> 42.6 tok/s, replies byte-identical at temperature 0.
    /// The token is known only ~0.02 ms before this point (the loop between
    /// steps is the sampler), so starting it earlier gains nothing.
    static let pleGatherOverlap =
        ProcessInfo.processInfo.environment["EMONE_PLE_GATHER_OVERLAP"] != "0"

    /// `gatherPLERows` without the wait: the rows are read while the caller
    /// encodes the embedding. nil for families without PLE. The block's
    /// input buffer must not be read until the returned gather is joined.
    func beginPLEGather(token: Int32) -> NgramTableReader.PendingGather? {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return nil }
        let rows = advancePLEContext(token: token, hash: hash)
        return table.beginGather(rows: rows, into: ple.embedding.contents())
    }

    /// Pushes `token` onto the hashed context and returns its row ids.
    private func advancePLEContext(token: Int32, hash: PLEHash) -> [UInt32] {
        pleContext.insert(token, at: 0)
        if pleContext.count > hash.ngramSize {
            pleContext.removeLast(pleContext.count - hash.ngramSize)
        }
        return hash.rows(context: pleContext)
    }

    /// Rewinds the n-gram block's carried state after a speculative pass whose
    /// rows were not all accepted.
    func rewindPLE(acceptedRows: Int, passRows: Int) {
        guard pleBlock != nil, acceptedRows < passRows else { return }
        pleBlock?.rewindWindow(acceptedRows: acceptedRows, passRows: passRows)
        // The hashed context must drop the same rows, or every later token's
        // n-gram ids are computed one position out.
        let discard = min(passRows - acceptedRows, pleContext.count)
        pleContext.removeFirst(discard)
    }

    /// Clears the state that spans a completion: the convolution history and
    /// the token context it hashes. Leaving either in place would let one
    /// prompt's trailing n-grams open the next one.
    func resetPLEState() {
        pleContext.removeAll(keepingCapacity: true)
        pleBlock?.resetState()
    }

    /// Encodes the n-gram block on the layers that carry one.
    func encodePLEDecode(
        commandBuffer: MTLCommandBuffer,
        layer: Int, position: Int, eps: Float
    ) throws {
        guard let ple = pleBlock,
            cfg.ple.layerIndices.contains(layer)
        else { return }
        if activationDumpActive(position: position) {
            dumpActivation("L\(layer)_ple_pre", hidden, count: residualWidth, position: position)
        }
        let weights = PLEBlock.Weights(
            keyProj: projection(try model.pleKeyProj(layer: layer)),
            valueProj: projection(try model.pleValueProj(layer: layer)),
            normKey: vector(try model.pleNormKey(layer: layer)),
            normQuery: vector(try model.pleNormQuery(layer: layer)),
            normConv: vector(try model.pleNormConv(layer: layer)),
            conv1d: vector(try model.pleConv(layer: layer)))
        try ple.encodeDecode(
            commandBuffer: commandBuffer,
            streamsBuffer: hidden,
            weights: weights, eps: eps)
    }

    /// Gathers a whole prefill chunk's n-gram rows.
    ///
    /// Unlike decode, the context for row `i` is the chunk's own tokens plus
    /// whatever preceded the chunk, so this walks the chunk in order and
    /// leaves `pleContext` positioned for the next one.
    ///
    /// The row ids are hashed first, in order, because each token's context is
    /// the tokens before it; then the whole chunk's rows are read together.
    /// They land token-major, head order within a token -- where the one-token
    /// gathers used to put them.
    func gatherPLERowsPrefill(tokens: ArraySlice<Int32>) throws {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return }
        var rows: [UInt32] = []
        rows.reserveCapacity(tokens.count * hash.headCount)
        for token in tokens {
            pleContext.insert(token, at: 0)
            if pleContext.count > hash.ngramSize {
                pleContext.removeLast(pleContext.count - hash.ngramSize)
            }
            let tokenRows = hash.rows(context: pleContext)
            precondition(
                tokenRows.count == hash.headCount, "PLE hash returned \(tokenRows.count) rows")
            rows += tokenRows
        }
        try table.gatherConcurrently(rows: rows, into: ple.embedding.contents())
    }

    /// Encodes the n-gram block over a whole prefill chunk.
    func encodePLEPrefill(
        commandBuffer: MTLCommandBuffer,
        hidden: MTLBuffer,
        layer: Int, tokens: Int, eps: Float
    ) throws {
        guard let ple = pleBlock,
            cfg.ple.layerIndices.contains(layer)
        else { return }
        let weights = PLEBlock.Weights(
            keyProj: projection(try model.pleKeyProj(layer: layer)),
            valueProj: projection(try model.pleValueProj(layer: layer)),
            normKey: vector(try model.pleNormKey(layer: layer)),
            normQuery: vector(try model.pleNormQuery(layer: layer)),
            normConv: vector(try model.pleNormConv(layer: layer)),
            conv1d: vector(try model.pleConv(layer: layer)))
        try ple.encodeRows(
            commandBuffer: commandBuffer,
            streamsBuffer: hidden, weights: weights,
            tokens: tokens, eps: eps
        ) {
            [self] cb, proj, x, y, rows, columns, count in
            // Same reason as the hyper-connection gate: a promoted projection
            // has no scales or biases for the batched QMM to read.
            if proj.isBF16 {
                let halfBytes = MemoryLayout<Float16>.stride
                for row in 0..<count {
                    try bf16Projection.encode(
                        commandBuffer: cb,
                        weights: proj.weights,
                        weightsOffset: proj.weightsOffset,
                        x: x, xOffset: row * columns * halfBytes,
                        y: y, yOffset: row * rows * halfBytes,
                        m: UInt32(rows), n: UInt32(columns))
                }
                return
            }
            try encodePrefillBatchedProjection(
                commandBuffer: cb,
                weights: proj.weights,
                weightsOffset: proj.weightsOffset,
                scales: proj.scales,
                scalesOffset: proj.scalesOffset,
                biases: proj.biases,
                biasesOffset: proj.biasesOffset,
                x: x, y: y,
                tokens: count, rows: rows, columns: columns)
        }
    }

    private func projection(_ view: TensorView) -> PLEBlock.Projection {
        PLEBlock.Projection(
            weights: view.buffer,
            weightsOffset: Int(view.offset),
            scales: view.buffer,
            scalesOffset: Int(view.scaleOffset),
            biases: view.buffer,
            biasesOffset: Int(view.biasOffset),
            isBF16: view.dtype == 1)
    }

    private func vector(_ view: TensorView) -> PLEBlock.Vector {
        PLEBlock.Vector(buffer: view.buffer, offset: Int(view.offset))
    }
}

extension RealForwardRunner {
    /// The shared expert's scalar gate, whichever way it is stored.
    ///
    /// The gate is one row of D and its error does not average over anything,
    /// which is why the 8-bit build promotes it to the checkpoint's bf16. The
    /// dtype travels on the tensor, not the slot, so the choice is made here
    /// rather than when the kernels are built.
    func encodeScalarGate(
        commandBuffer: MTLCommandBuffer,
        view: TensorView,
        x: MTLBuffer, xOffset: Int = 0,
        y: MTLBuffer, yOffset: Int = 0,
        n: UInt32
    ) throws {
        if view.dtype == 1 {
            try requireBF16ScalarGate().encode(
                commandBuffer: commandBuffer,
                weights: view.buffer,
                weightsOffset: Int(view.offset),
                x: x, xOffset: xOffset,
                y: y, yOffset: yOffset,
                m: 1, n: n)
        } else {
            try requireInt8ScalarGate().encode(
                commandBuffer: commandBuffer,
                weights: view.buffer,
                weightsOffset: Int(view.offset),
                scales: view.buffer,
                scalesOffset: Int(view.scaleOffset),
                biases: view.buffer,
                biasesOffset: Int(view.biasOffset),
                x: x, xOffset: xOffset,
                y: y, yOffset: yOffset,
                m: 1, n: n)
        }
    }

    /// A batched prefill projection that the scalar `prefillQMM` serves by
    /// default: the hyper-connection gates, the QSA indexer and the PLE block.
    /// With `prefillWideMPP` it goes to the MPP tensor-op QMM when this GPU has
    /// one and the shape fits (both kernels are built for the attention width),
    /// and to `prefillQMM` otherwise.
    func encodePrefillBatchedProjection(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int,
        scales: MTLBuffer, scalesOffset: Int,
        biases: MTLBuffer, biasesOffset: Int,
        x: MTLBuffer, y: MTLBuffer, yOffset: Int = 0,
        tokens: Int, rows: Int, columns: Int
    ) throws {
        if let simdgroup = prefillSimdgroupQMMKernel,
            simdgroup.accepts(bits: model.attentionWeightBits, n: rows, k: columns)
        {
            try simdgroup.encode(
                commandBuffer: commandBuffer,
                weights: weights, weightsOffset: weightsOffset,
                scales: scales, scalesOffset: scalesOffset,
                biases: biases, biasesOffset: biasesOffset,
                x: x, y: y, yOffset: yOffset,
                t: tokens, n: rows, k: columns, bits: model.attentionWeightBits)
            return
        }
        if prefillWideMPP, let mpp = prefillMPPAffineInt4,
            try mpp.encode(
                commandBuffer: commandBuffer,
                weights: weights, weightsOffset: weightsOffset,
                scales: scales, scalesOffset: scalesOffset,
                biases: biases, biasesOffset: biasesOffset,
                x: x, y: y, yOffset: yOffset,
                m: tokens, n: rows, k: columns) == .affineThreadgroupF16
        {
            return
        }
        try prefillQMM.encode(
            commandBuffer: commandBuffer,
            weights: weights, weightsOffset: weightsOffset,
            scales: scales, scalesOffset: scalesOffset,
            biases: biases, biasesOffset: biasesOffset,
            x: x, y: y, yOffset: yOffset,
            t: tokens, n: rows, k: columns)
    }

    /// `encodeScalarGate` for a run of rows in one encoder (see `GEMVRows`).
    func encodeScalarGateRows(
        commandBuffer: MTLCommandBuffer,
        view: TensorView,
        x: MTLBuffer, y: MTLBuffer, run: GEMVRows,
        n: UInt32
    ) throws {
        if view.dtype == 1 {
            try requireBF16ScalarGate().encodeRows(
                commandBuffer: commandBuffer,
                weights: view.buffer,
                weightsOffset: Int(view.offset),
                x: x, y: y, rows: run,
                m: 1, n: n)
        } else {
            try requireInt8ScalarGate().encodeRows(
                commandBuffer: commandBuffer,
                weights: view.buffer,
                weightsOffset: Int(view.offset),
                scales: view.buffer,
                scalesOffset: Int(view.scaleOffset),
                biases: view.buffer,
                biasesOffset: Int(view.biasOffset),
                x: x, y: y, rows: run,
                m: 1, n: n)
        }
    }
}
