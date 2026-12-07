import Foundation
import Metal
import Testing

@testable import Emone

/// The verify-pass router and shared expert (`EMONE_VERIFY_ROWS`) run
/// decode's kernels over several rows at once. Each row has to come out as
/// the bits decode writes for that token alone -- the picks, their weights and
/// the shared branch -- or verify would not reproduce plain decoding.
@Suite struct VerifyRowsMoETests {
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

    /// 64 experts over a 256-wide hidden, top-8, 8-bit router: once on the
    /// generic pipelines and once on an instance specialized for the shape.
    @Test(arguments: [false, true], [1, 7, 16])
    func routerRowsMatchTheDecodeRouterExactly(specialized: Bool, rows: Int) throws {
        let ctx = try MetalContext()
        let (experts, d, k) = (64, 256, 8)
        let moe =
            try specialized
            ? MoE(
                context: ctx, siluActivation: true, specializedD: UInt32(d), specializedF: 128,
                specializedNumExperts: UInt32(experts))
            : MoE(context: ctx, siluActivation: true)
        var rng = LCG(state: UInt64(rows * 17 + (specialized ? 1 : 0)))
        let groups = experts * d / Quantization.groupSize
        let weights = try Self.buffer(
            ctx, (0..<(experts * d)).map { _ in UInt8(rng.next() & 0xFF) })
        let scales = try Self.buffer(
            ctx, (0..<groups).map { _ in Self.bf16(0.01 + abs(rng.unit()) * 0.05) })
        let biases = try Self.buffer(ctx, (0..<groups).map { _ in Self.bf16(rng.unit() * 0.1) })
        let effective = try Self.buffer(
            ctx, (0..<d).map { _ in Self.bf16(0.5 + abs(rng.unit())) })
        let perExpert = try Self.buffer(
            ctx, (0..<experts).map { _ in Self.bf16(0.6 + abs(rng.unit()) * 0.8) })
        let hiddenStride = d + 64
        let hiddenValues = (0..<(rows * hiddenStride)).map { _ in Float16(rng.unit()) }
        let hidden = try Self.buffer(ctx, hiddenValues)
        let half = MemoryLayout<Float16>.stride
        let word = MemoryLayout<UInt32>.stride
        let cb = try #require(ctx.queue.makeCommandBuffer())
        var decodeIDs: [MTLBuffer] = []
        var decodeWeights: [MTLBuffer] = []
        for row in 0..<rows {
            let rowHidden = try Self.buffer(
                ctx, Array(hiddenValues[(row * hiddenStride)..<(row * hiddenStride + d)]))
            let ids = try Self.zeroed(ctx, bytes: k * word)
            let picks = try Self.zeroed(ctx, bytes: k * half)
            try moe.encodeRouter(
                commandBuffer: cb, weights: weights, scales: scales, biases: biases,
                hidden: rowHidden, effectiveScale: effective, perExpertScale: perExpert,
                outIndices: ids, outWeights: picks,
                numExperts: UInt32(experts), d: UInt32(d), topK: UInt32(k))
            decodeIDs.append(ids)
            decodeWeights.append(picks)
        }
        let rowIDs = try Self.zeroed(ctx, bytes: rows * k * word)
        let rowWeights = try Self.zeroed(ctx, bytes: rows * k * half)
        let encoded = try moe.encodeRouterRows(
            commandBuffer: cb, weights: weights, scales: scales, biases: biases,
            hidden: hidden, hiddenStrideElements: hiddenStride,
            effectiveScale: effective, perExpertScale: perExpert,
            outIndices: rowIDs, outWeights: rowWeights,
            rows: rows, numExperts: UInt32(experts), d: UInt32(d), topK: UInt32(k))
        #expect(encoded)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        for row in 0..<rows {
            #expect(
                memcmp(rowIDs.contents() + row * k * word, decodeIDs[row].contents(), k * word)
                    == 0, "ids, row \(row)")
            #expect(
                memcmp(
                    rowWeights.contents() + row * k * half, decodeWeights[row].contents(),
                    k * half) == 0, "weights, row \(row)")
        }
        // And it routed: not every row picked experts 0...7.
        let ids = rowIDs.contents().bindMemory(to: UInt32.self, capacity: rows * k)
        #expect((0..<(rows * k)).contains { ids[$0] >= UInt32(k) })
    }

    /// More rows than the scratch holds are refused, not truncated.
    @Test func routerRowsRefuseMoreRowsThanTheScratch() throws {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, siluActivation: true)
        let scratch = try Self.zeroed(ctx, bytes: 1 << 20)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let encoded = try moe.encodeRouterRows(
            commandBuffer: cb, weights: scratch, scales: scratch, biases: scratch,
            hidden: scratch, hiddenStrideElements: 256,
            effectiveScale: scratch, perExpertScale: scratch,
            outIndices: scratch, outWeights: scratch,
            rows: MoE.maxRouterRows + 1, numExperts: 64, d: 256, topK: 8)
        #expect(!encoded)
    }

    /// The 4-bit shared expert over 1 to 16 rows against `encode` per row.
    @Test(arguments: [1, 6, 8, 11, 16])
    func sharedExpertRowsMatchTheDecodeBlockExactly(rows: Int) throws {
        let ctx = try MetalContext()
        let runtime = try SharedExpertInt4(context: ctx, siluActivation: true)
        let (d, f) = (256, 128)
        var rng = LCG(state: UInt64(0x5E + rows))
        func projection(rows m: Int, cols n: Int) throws -> SharedExpertProjection {
            let groups = m * n / Quantization.groupSize
            return SharedExpertProjection(
                weights: try Self.buffer(
                    ctx, (0..<(m * n / 2)).map { _ in UInt8(rng.next() & 0xFF) }),
                scales: try Self.buffer(
                    ctx, (0..<groups).map { _ in Self.bf16(0.002 + abs(rng.unit()) * 0.01) }),
                biases: try Self.buffer(
                    ctx, (0..<groups).map { _ in Self.bf16(rng.unit() * 0.02) }),
                rows: UInt32(m), cols: UInt32(n))
        }
        let gate = try projection(rows: f, cols: d)
        let up = try projection(rows: f, cols: d)
        let down = try projection(rows: d, cols: f)
        let x = try Self.buffer(ctx, (0..<(rows * d)).map { _ in Float16(rng.unit()) })
        let half = MemoryLayout<Float16>.stride
        let bytes = rows * d * half
        let perRow = try Self.zeroed(ctx, bytes: bytes)
        let together = try Self.zeroed(ctx, bytes: bytes)
        let oneGate = try Self.zeroed(ctx, bytes: f * half)
        let oneUp = try Self.zeroed(ctx, bytes: f * half)
        let oneAct = try Self.zeroed(ctx, bytes: f * half)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for row in 0..<rows {
            try runtime.encode(
                commandBuffer: cb, x: x, xOffset: row * d * half,
                gate: gate, up: up, down: down, y: perRow, yOffset: row * d * half,
                scratchGate: oneGate, scratchUp: oneUp, scratchAct: oneAct)
        }
        let encoded = try runtime.encodeRows(
            commandBuffer: cb, x: x, xStrideElements: d,
            gate: gate, up: up, down: down, y: together, yStrideElements: d,
            scratchGate: try Self.zeroed(ctx, bytes: rows * f * half),
            scratchUp: try Self.zeroed(ctx, bytes: rows * f * half),
            scratchAct: try Self.zeroed(ctx, bytes: rows * f * half),
            rows: rows)
        #expect(encoded)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect(memcmp(perRow.contents(), together.contents(), bytes) == 0)
        let untouched = try Self.zeroed(ctx, bytes: bytes)
        #expect(memcmp(untouched.contents(), together.contents(), bytes) != 0)
    }
}
