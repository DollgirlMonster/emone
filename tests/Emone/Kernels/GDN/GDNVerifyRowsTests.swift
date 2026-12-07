import Foundation
import Metal
import Testing

@testable import Emone

/// A verify block (`EMONE_VERIFY_ROWS`) runs the GDN scan with decode's conv
/// order (`gdn_conv_mix_rows`) and the sequential recurrence, even on a GDN
/// built with the chunked one. Every row has to come out as the bits the decode
/// chain writes for that token, and the block has to leave the conv tail and
/// the recurrent state exactly as that many decode steps leave them, with the
/// recurrence carrying one, two or four value rows a simdgroup
/// (`GDN.stepRowsPerSimd`), at a key head of 32 and of 128 (Qwen 3.6's).
@Suite struct GDNVerifyRowsTests {
    private static let keyHeadDims = [32, 128]

    private static func config(keyHeadDim: Int) -> LinearAttentionConfig {
        LinearAttentionConfig(
            numKHeads: 2, numVHeads: 4, keyHeadDim: keyHeadDim, valueHeadDim: 32,
            convKernelSize: 4)
    }

    private struct LCG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        mutating func unit() -> Float { Float(next() % 20_001) / 10_000 - 1 }
    }

    private static func bf16(_ value: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: value.bitPattern >> 16)
    }

    private static func buffer<T>(_ ctx: MetalContext, _ values: [T]) throws -> MTLBuffer {
        try #require(
            values.withUnsafeBytes { raw in
                raw.baseAddress.flatMap {
                    ctx.device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
                }
            })
    }

    private static func zeroed(_ ctx: MetalContext, bytes: Int) throws -> MTLBuffer {
        let made = try #require(ctx.device.makeBuffer(length: bytes, options: .storageModeShared))
        memset(made.contents(), 0, bytes)
        return made
    }

    private struct Inputs {
        let convW, aLog, dtBias, normW, qkv, a, b, z: MTLBuffer
        let tail: [Float16]
        let state: [Float]
    }

    private static func inputs(
        _ ctx: MetalContext, _ cfg: LinearAttentionConfig, rows: Int
    ) throws -> Inputs {
        var rng = LCG(state: UInt64(0x9D + rows))
        let channels = cfg.qkvDim
        let taps = cfg.convKernelSize
        let heads = cfg.numVHeads
        return Inputs(
            convW: try buffer(ctx, (0..<(channels * taps)).map { _ in bf16(rng.unit() * 0.4) }),
            aLog: try buffer(ctx, (0..<heads).map { _ in bf16(0.2 + rng.unit() * 1.2) }),
            dtBias: try buffer(ctx, (0..<heads).map { _ in bf16(rng.unit() * 0.5) }),
            normW: try buffer(ctx, (0..<cfg.valueHeadDim).map { _ in bf16(1 + rng.unit() * 0.5) }),
            qkv: try buffer(ctx, (0..<(rows * channels)).map { _ in Float16(rng.unit()) }),
            a: try buffer(ctx, (0..<(rows * heads)).map { _ in Float16(rng.unit()) }),
            b: try buffer(ctx, (0..<(rows * heads)).map { _ in Float16(rng.unit()) }),
            z: try buffer(ctx, (0..<(rows * cfg.valueDim)).map { _ in Float16(rng.unit()) }),
            tail: (0..<((taps - 1) * channels)).map { _ in Float16(rng.unit()) },
            state: (0..<(heads * cfg.valueHeadDim * cfg.keyHeadDim)).map { _ in
                rng.unit() * 0.1
            })
    }

    /// Two to sixteen rows: shorter and longer than the conv history (3), and
    /// past the chunked recurrence's eight-token chunk.
    @Test(arguments: [2, 3, 5, 8, 16], [1, 2, 4])
    func verifyRowsMatchSequentialDecodeExactly(rows: Int, stepRows: Int) throws {
        let ctx = try MetalContext()
        for keyHeadDim in Self.keyHeadDims {
            try verifyRowsMatchDecode(
                ctx, Self.config(keyHeadDim: keyHeadDim), rows: rows, stepRows: stepRows)
        }
    }

    private func verifyRowsMatchDecode(
        _ ctx: MetalContext, _ cfg: LinearAttentionConfig, rows: Int, stepRows: Int
    ) throws {
        let gdn = try GDN(context: ctx, config: cfg, chunkedPrefill: true)
        gdn.stepRowsPerSimd = stepRows
        #expect(gdn.stepRowsInUse == stepRows)
        let input = try Self.inputs(ctx, cfg, rows: rows)
        let half = MemoryLayout<Float16>.stride
        let (channels, heads, width) = (cfg.qkvDim, cfg.numVHeads, cfg.valueDim)
        let outBytes = rows * width * half

        // Decode: one token at a time, tail and state carried in place.
        let decodeTail = try Self.buffer(ctx, input.tail)
        let decodeState = try Self.buffer(ctx, input.state)
        let convOne = try Self.zeroed(ctx, bytes: channels * half)
        let yOne = try Self.zeroed(ctx, bytes: width * half)
        let decodeOut = try Self.zeroed(ctx, bytes: outBytes)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for t in 0..<rows {
            try gdn.encodeConvDecode(
                commandBuffer: cb, tail: decodeTail, qkv: input.qkv, qkvOffset: t * channels * half,
                convWeight: input.convW, convWeightOffset: 0, out: convOne)
            try gdn.encodeQKNorm(commandBuffer: cb, convOut: convOne)
            try gdn.encodeDeltaStepDecode(
                commandBuffer: cb, convOut: convOne,
                aProj: input.a, aProjOffset: t * heads * half,
                bProj: input.b, bProjOffset: t * heads * half,
                aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
                state: decodeState, y: yOne)
            try gdn.encodeGatedNorm(
                commandBuffer: cb, y: yOne, z: input.z, zOffset: t * width * half,
                weight: input.normW, weightOffset: 0, out: decodeOut, outOffset: t * width * half)
        }

        // The verify block: every row at once, as the prefill layer runs it.
        let blockTail = try Self.buffer(ctx, input.tail)
        let blockState = try Self.buffer(ctx, input.state)
        let convRows = try Self.zeroed(ctx, bytes: rows * channels * half)
        let yRows = try Self.zeroed(ctx, bytes: outBytes)
        let blockOut = try Self.zeroed(ctx, bytes: outBytes)
        try gdn.encodeConvPrefill(
            commandBuffer: cb, tail: blockTail, qkvRows: input.qkv,
            convWeight: input.convW, convWeightOffset: 0, out: convRows,
            rows: rows, decodeOrder: true)
        try gdn.encodeConvTailUpdate(
            commandBuffer: cb, tail: blockTail, qkvRows: input.qkv, rows: rows)
        try gdn.encodeQKNorm(commandBuffer: cb, convOut: convRows, rows: rows)
        try gdn.encodeDeltaStepPrefill(
            commandBuffer: cb, convOut: convRows, aProj: input.a, bProj: input.b,
            aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
            state: blockState, y: yRows, rows: rows, stepwise: true)
        try gdn.encodeGatedNorm(
            commandBuffer: cb, y: yRows, z: input.z, weight: input.normW, weightOffset: 0,
            out: blockOut, rows: rows)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let shape = "Dk \(cfg.keyHeadDim)"
        #expect(
            memcmp(decodeOut.contents(), blockOut.contents(), outBytes) == 0, "outputs, \(shape)")
        #expect(
            memcmp(decodeState.contents(), blockState.contents(), input.state.count * 4) == 0,
            "state, \(shape)")
        #expect(
            memcmp(decodeTail.contents(), blockTail.contents(), input.tail.count * half) == 0,
            "conv tail, \(shape)")
        // And it computed something: not every output is zero.
        let untouched = try Self.zeroed(ctx, bytes: outBytes)
        #expect(memcmp(untouched.contents(), blockOut.contents(), outBytes) != 0)
    }

    /// A speculative block keeps any prefix of its rows, so the block has to
    /// leave, for each row but the last, the recurrent state and conv tail
    /// that many decode steps would: the checkpoint after row r is exactly the
    /// state after decode step r. (The last row's is the live state, which the
    /// test above pins.)
    @Test(arguments: [2, 3, 5, 16], [1, 2, 4])
    func blockCheckpointsMatchDecodeAfterEachRow(rows: Int, stepRows: Int) throws {
        let ctx = try MetalContext()
        for keyHeadDim in Self.keyHeadDims {
            try checkpointsMatchDecode(
                ctx, Self.config(keyHeadDim: keyHeadDim), rows: rows, stepRows: stepRows)
        }
    }

    private func checkpointsMatchDecode(
        _ ctx: MetalContext, _ cfg: LinearAttentionConfig, rows: Int, stepRows: Int
    ) throws {
        let gdn = try GDN(context: ctx, config: cfg, chunkedPrefill: true)
        gdn.stepRowsPerSimd = stepRows
        #expect(gdn.stepRowsInUse == stepRows)
        let input = try Self.inputs(ctx, cfg, rows: rows)
        let half = MemoryLayout<Float16>.stride
        let (channels, heads, width) = (cfg.qkvDim, cfg.numVHeads, cfg.valueDim)
        let stateBytes = input.state.count * 4
        let tailBytes = input.tail.count * half
        let kept = rows - 1

        // Decode, copying the state and tail out after every step.
        let decodeTail = try Self.buffer(ctx, input.tail)
        let decodeState = try Self.buffer(ctx, input.state)
        let convOne = try Self.zeroed(ctx, bytes: channels * half)
        let yOne = try Self.zeroed(ctx, bytes: width * half)
        let decodeOut = try Self.zeroed(ctx, bytes: rows * width * half)
        let stepStates = try Self.zeroed(ctx, bytes: kept * stateBytes)
        let stepTails = try Self.zeroed(ctx, bytes: kept * tailBytes)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for t in 0..<rows {
            try gdn.encodeConvDecode(
                commandBuffer: cb, tail: decodeTail, qkv: input.qkv, qkvOffset: t * channels * half,
                convWeight: input.convW, convWeightOffset: 0, out: convOne)
            try gdn.encodeQKNorm(commandBuffer: cb, convOut: convOne)
            try gdn.encodeDeltaStepDecode(
                commandBuffer: cb, convOut: convOne,
                aProj: input.a, aProjOffset: t * heads * half,
                bProj: input.b, bProjOffset: t * heads * half,
                aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
                state: decodeState, y: yOne)
            try gdn.encodeGatedNorm(
                commandBuffer: cb, y: yOne, z: input.z, zOffset: t * width * half,
                weight: input.normW, weightOffset: 0, out: decodeOut, outOffset: t * width * half)
            if t < kept {
                let blit = try #require(cb.blitEncoder())
                blit.copy(
                    from: decodeState, sourceOffset: 0, to: stepStates,
                    destinationOffset: t * stateBytes, size: stateBytes)
                blit.copy(
                    from: decodeTail, sourceOffset: 0, to: stepTails,
                    destinationOffset: t * tailBytes, size: tailBytes)
                blit.endEncoding()
            }
        }

        // The block, with its checkpoints, in the order the prefill layer
        // encodes them: tail checkpoints before the tail update.
        let blockTail = try Self.buffer(ctx, input.tail)
        let blockState = try Self.buffer(ctx, input.state)
        let convRows = try Self.zeroed(ctx, bytes: rows * channels * half)
        let yRows = try Self.zeroed(ctx, bytes: rows * width * half)
        let checkpointStates = try Self.zeroed(ctx, bytes: kept * stateBytes)
        let checkpointTails = try Self.zeroed(ctx, bytes: kept * tailBytes)
        try gdn.encodeConvPrefill(
            commandBuffer: cb, tail: blockTail, qkvRows: input.qkv,
            convWeight: input.convW, convWeightOffset: 0, out: convRows,
            rows: rows, decodeOrder: true)
        try gdn.encodeConvTailRowsCheckpoint(
            commandBuffer: cb, tail: blockTail, qkvRows: input.qkv,
            checkpoint: checkpointTails, rows: kept)
        try gdn.encodeConvTailUpdate(
            commandBuffer: cb, tail: blockTail, qkvRows: input.qkv, rows: rows)
        try gdn.encodeQKNorm(commandBuffer: cb, convOut: convRows, rows: rows)
        try gdn.encodeDeltaStepPrefill(
            commandBuffer: cb, convOut: convRows, aProj: input.a, bProj: input.b,
            aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
            state: blockState, checkpointState: checkpointStates, checkpointRows: kept,
            y: yRows, rows: rows, stepwise: true)
        cb.commitEncoded()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        for r in 0..<kept {
            #expect(
                memcmp(
                    stepStates.contents() + r * stateBytes,
                    checkpointStates.contents() + r * stateBytes, stateBytes) == 0,
                "state after row \(r), Dk \(cfg.keyHeadDim)")
            #expect(
                memcmp(
                    stepTails.contents() + r * tailBytes,
                    checkpointTails.contents() + r * tailBytes, tailBytes) == 0,
                "conv tail after row \(r), Dk \(cfg.keyHeadDim)")
        }
        // The live state still ends after the last row, as decode does.
        #expect(memcmp(decodeState.contents(), blockState.contents(), stateBytes) == 0)
        #expect(memcmp(decodeTail.contents(), blockTail.contents(), tailBytes) == 0)
    }
}
