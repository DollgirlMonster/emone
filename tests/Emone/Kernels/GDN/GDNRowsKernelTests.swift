import Foundation
import Metal
import Testing

@testable import Emone

/// `gdn_delta_step_rows` (two or four value rows a simdgroup) standing in for
/// the one-row recurrence outside a verify block: plain decode
/// (`GDN.decodeRowsPerSimd`, one token against `gdn_delta_step_decode`) and
/// sequential prefill (`GDN.prefillRowsPerSimd`, against
/// `gdn_delta_step_prefill`, with and without the first-token snapshot). Every
/// output, the state and the snapshot have to be the one-row kernels' bits.
@Suite struct GDNRowsKernelTests {
    private static let shapes = [
        LinearAttentionConfig(
            numKHeads: 2, numVHeads: 4, keyHeadDim: 32, valueHeadDim: 32, convKernelSize: 4),
        // Qwen 3.6 / Qwen 4's linear attention.
        LinearAttentionConfig(
            numKHeads: 16, numVHeads: 32, keyHeadDim: 128, valueHeadDim: 128,
            convKernelSize: 4),
    ]

    private struct LCG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        mutating func unit() -> Float { Float(next() % 20_001) / 10_000 - 1 }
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

    /// Random recurrence inputs for `rows` tokens: conv output [T, C], a and
    /// b [T, Hv], A_log and dt_bias [Hv] (bf16), and a starting state.
    private struct Inputs {
        let convOut, a, b, aLog, dtBias: MTLBuffer
        let state: [Float]
    }

    private static func inputs(
        _ ctx: MetalContext, _ cfg: LinearAttentionConfig, rows: Int
    ) throws -> Inputs {
        var rng = LCG(state: UInt64(0x51 + rows * 7 + cfg.keyHeadDim))
        let heads = cfg.numVHeads
        func bf16(_ value: Float) -> UInt16 { UInt16(truncatingIfNeeded: value.bitPattern >> 16) }
        return Inputs(
            convOut: try buffer(ctx, (0..<(rows * cfg.qkvDim)).map { _ in Float16(rng.unit()) }),
            a: try buffer(ctx, (0..<(rows * heads)).map { _ in Float16(rng.unit()) }),
            b: try buffer(ctx, (0..<(rows * heads)).map { _ in Float16(rng.unit()) }),
            aLog: try buffer(ctx, (0..<heads).map { _ in bf16(0.2 + rng.unit() * 1.2) }),
            dtBias: try buffer(ctx, (0..<heads).map { _ in bf16(rng.unit() * 0.5) }),
            state: (0..<(heads * cfg.valueHeadDim * cfg.keyHeadDim)).map { _ in
                rng.unit() * 0.1
            })
    }

    /// Decode steps one token at a time, one-row and `rows` a simdgroup side
    /// by side: each step's output and the final state.
    @Test(arguments: [2, 4])
    func decodeRowsMatchOneRowDecode(rows: Int) throws {
        let ctx = try MetalContext()
        for cfg in Self.shapes {
            let steps = 3
            let gdn = try GDN(context: ctx, config: cfg, chunkedPrefill: true)
            #expect(gdn.rowsInUse(rows) == rows)
            let input = try Self.inputs(ctx, cfg, rows: steps)
            let half = MemoryLayout<Float16>.stride
            let width = cfg.valueDim
            let states = try (0..<2).map { _ in try Self.buffer(ctx, input.state) }
            let outs = try (0..<2).map { _ in try Self.zeroed(ctx, bytes: steps * width * half) }
            for (index, perSimd) in [1, rows].enumerated() {
                gdn.decodeRowsPerSimd = perSimd
                let cb = try #require(ctx.queue.makeCommandBuffer())
                for t in 0..<steps {
                    try gdn.encodeDeltaStepDecode(
                        commandBuffer: cb,
                        convOut: input.convOut, convOutOffset: t * cfg.qkvDim * half,
                        aProj: input.a, aProjOffset: t * cfg.numVHeads * half,
                        bProj: input.b, bProjOffset: t * cfg.numVHeads * half,
                        aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
                        state: states[index], y: outs[index], yOffset: t * width * half)
                }
                cb.commit()
                cb.waitUntilCompleted()
                #expect(cb.error == nil)
            }
            let shape = "Dk \(cfg.keyHeadDim), Hv \(cfg.numVHeads)"
            #expect(
                memcmp(outs[0].contents(), outs[1].contents(), steps * width * half) == 0,
                "outputs, \(shape)")
            #expect(
                memcmp(states[0].contents(), states[1].contents(), input.state.count * 4) == 0,
                "state, \(shape)")
            let untouched = try Self.zeroed(ctx, bytes: steps * width * half)
            #expect(memcmp(untouched.contents(), outs[1].contents(), steps * width * half) != 0)
        }
    }

    /// Sequential prefill on a GDN without the chunked kernel: one token,
    /// fewer than and past one wave of rows, with and without the snapshot
    /// after the first token (the MTP pair's).
    @Test(arguments: [1, 7, 33], [2, 4])
    func sequentialPrefillRowsMatchOneRow(tokens: Int, rows: Int) throws {
        let ctx = try MetalContext()
        for cfg in Self.shapes {
            for snapshot in [false, true] {
                try prefillMatches(ctx, cfg, tokens: tokens, rows: rows, snapshot: snapshot)
            }
        }
    }

    private func prefillMatches(
        _ ctx: MetalContext, _ cfg: LinearAttentionConfig, tokens: Int, rows: Int,
        snapshot: Bool
    ) throws {
        let gdn = try GDN(context: ctx, config: cfg, chunkedPrefill: false)
        #expect(gdn.rowsInUse(rows) == rows)
        let input = try Self.inputs(ctx, cfg, rows: tokens)
        let half = MemoryLayout<Float16>.stride
        let outBytes = tokens * cfg.valueDim * half
        let stateBytes = input.state.count * 4
        let states = try (0..<2).map { _ in try Self.buffer(ctx, input.state) }
        let outs = try (0..<2).map { _ in try Self.zeroed(ctx, bytes: outBytes) }
        let snaps = try (0..<2).map { _ in try Self.zeroed(ctx, bytes: stateBytes) }
        for (index, perSimd) in [1, rows].enumerated() {
            gdn.prefillRowsPerSimd = perSimd
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try gdn.encodeDeltaStepPrefill(
                commandBuffer: cb, convOut: input.convOut, aProj: input.a, bProj: input.b,
                aLog: input.aLog, aLogOffset: 0, dtBias: input.dtBias, dtBiasOffset: 0,
                state: states[index], checkpointState: snapshot ? snaps[index] : nil,
                y: outs[index], rows: tokens)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
        }
        let shape = "Dk \(cfg.keyHeadDim), Hv \(cfg.numVHeads), snapshot \(snapshot)"
        #expect(memcmp(outs[0].contents(), outs[1].contents(), outBytes) == 0, "outputs, \(shape)")
        #expect(
            memcmp(states[0].contents(), states[1].contents(), stateBytes) == 0, "state, \(shape)")
        if snapshot {
            #expect(
                memcmp(snaps[0].contents(), snaps[1].contents(), stateBytes) == 0,
                "snapshot, \(shape)")
            let untouched = try Self.zeroed(ctx, bytes: stateBytes)
            #expect(memcmp(untouched.contents(), snaps[1].contents(), stateBytes) != 0)
        }
    }
}
