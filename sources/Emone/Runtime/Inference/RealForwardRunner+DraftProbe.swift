import Foundation
import Metal

/// The two pieces of the target model a block drafter borrows (DFlash reads
/// the target's own token embedding and LM head rather than carrying its
/// own), exposed for offline tools that run the drafter outside the runner.
///
/// Both run on their own buffers and their own command buffers, so they leave
/// the sequence state alone; call them only while no prefill or decode is in
/// flight on this runner.
extension RealForwardRunner {
    /// The raw token embedding of each id (no `sqrt(hidden)` scale, whatever
    /// the model's decode applies), widened to Float.
    public func probeEmbeddingRows(_ ids: [Int32]) throws -> [[Float]] {
        guard !ids.isEmpty else { return [] }
        let d = cfg.hiddenSize
        let rowBytes = d * MemoryLayout<Float16>.stride
        guard
            let out = ctx.device.makeBuffer(
                length: ids.count * rowBytes, options: .storageModeShared),
            let scratch = ctx.device.makeBuffer(length: rowBytes, options: .storageModePrivate),
            let cb = ctx.queue.makeCommandBuffer()
        else { throw ModelError.residentBufferWrapFailed }
        let emb = try model.embedding()
        for (index, token) in ids.enumerated() {
            if let affineEmbed {
                try affineEmbed.encode(
                    commandBuffer: cb,
                    table: emb.buffer, tableOffset: Int(emb.offset),
                    scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                    biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                    out: scratch, tokenId: UInt32(bitPattern: token),
                    d: UInt32(d), outScale: 1.0, vocab: UInt32(cfg.vocabSize))
            } else {
                try embedInt4.encode(
                    commandBuffer: cb,
                    table: emb.buffer, tableOffset: Int(emb.offset),
                    scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                    biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                    out: scratch, tokenId: UInt32(bitPattern: token),
                    d: UInt32(d), outScale: 1.0, vocab: UInt32(cfg.vocabSize))
            }
            guard let blit = cb.blitEncoder() else { throw MetalError.commandEncoderFailed }
            blit.copy(
                from: scratch, sourceOffset: 0, to: out,
                destinationOffset: index * rowBytes, size: rowBytes)
            blit.endEncoding()
        }
        cb.commitEncoded()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw ModelError.commandBufferFailed(detail: String(describing: error))
        }
        let base = out.contents().bindMemory(to: Float16.self, capacity: ids.count * d)
        return (0..<ids.count).map { row in (0..<d).map { Float(base[row * d + $0]) } }
    }

    /// The target's LM head over each row as given (no norm is applied: the
    /// caller passes rows already normed), returning each row's argmax id.
    public func probeHeadArgmax(_ rows: [[Float]]) throws -> [Int32] {
        try probeHeadTop(rows).map(\.id)
    }

    /// `probeHeadArgmax`, with the softmax probability of each argmax.
    public func probeHeadTop(_ rows: [[Float]]) throws -> [(id: Int32, prob: Float)] {
        guard !rows.isEmpty else { return [] }
        let d = cfg.hiddenSize
        let vocab = cfg.vocabSize
        let half = MemoryLayout<Float16>.stride
        let batch = 32
        let lm = try model.lmHead()
        guard
            let x = ctx.device.makeBuffer(length: batch * d * half, options: .storageModeShared),
            let y = ctx.device.makeBuffer(
                length: batch * vocab * half, options: .storageModeShared)
        else { throw ModelError.residentBufferWrapFailed }
        var picks: [(id: Int32, prob: Float)] = []
        picks.reserveCapacity(rows.count)
        var first = 0
        while first < rows.count {
            let count = min(batch, rows.count - first)
            let xs = x.contents().bindMemory(to: Float16.self, capacity: batch * d)
            for row in 0..<count {
                precondition(rows[first + row].count == d, "row width \(rows[first + row].count)")
                for i in 0..<d { xs[row * d + i] = Float16(rows[first + row][i]) }
            }
            guard let cb = ctx.queue.makeCommandBuffer() else {
                throw MetalError.commandEncoderFailed
            }
            for row in 0..<count {
                try encodeHeadGEMV(
                    commandBuffer: cb,
                    weights: lm.buffer, weightsOffset: Int(lm.offset),
                    scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                    x: x, xOffset: row * d * half, y: y, yOffset: row * vocab * half,
                    m: UInt32(vocab), n: UInt32(d))
            }
            cb.commitEncoded()
            cb.waitUntilCompleted()
            if let error = cb.error {
                throw ModelError.commandBufferFailed(detail: String(describing: error))
            }
            let ys = y.contents().bindMemory(to: Float16.self, capacity: batch * vocab)
            for row in 0..<count {
                var best = 0
                var bestValue = -Float.infinity
                for v in 0..<vocab {
                    let value = Float(ys[row * vocab + v])
                    if value > bestValue {
                        bestValue = value
                        best = v
                    }
                }
                var total: Float = 0
                for v in 0..<vocab { total += exp(Float(ys[row * vocab + v]) - bestValue) }
                picks.append((Int32(best), 1 / total))
            }
            first += count
        }
        return picks
    }
}
