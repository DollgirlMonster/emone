import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

/// Holds the Inkling 2 layer kernels (`Metal/Inkling2/inkling2_layer.metal`)
/// to `layer_ops.json` and to `Inkling2LayerRef`, which
/// `Inkling2LayerRefTests` holds to the numpy ground truth.
///
/// The fixtures are small; the seeded cases run at the model's widths, past
/// one threadgroup, with partial threadgroups and the most states the mix
/// takes. Nothing here touches the expert kernels. Loads no model.
@Suite struct Inkling2LayerKernelTests {

    typealias Ops = Inkling2LayerRefTests.LayerOps
    typealias Buffers = Inkling2ExpertKernelTests

    static func floats(_ device: MTLDevice, _ values: [Double]) throws -> MTLBuffer {
        try Buffers.buffer(device, values: values.map { Float($0) })
    }

    static func readFloats(_ b: MTLBuffer, _ n: Int) -> [Float] {
        (0..<n).map { b.contents().load(fromByteOffset: $0 * 4, as: Float.self) }
    }

    static func half(_ rng: inout SplitMix64, _ n: Int, _ scale: Float) -> [Double] {
        (0..<n).map { _ in Double(Float16(rng.uniform(-scale, scale))) }
    }

    static func bfloat(_ rng: inout SplitMix64, _ n: Int, _ lo: Float, _ hi: Float) -> [Double] {
        (0..<n).map { _ in Double(Float(bitPattern: rng.uniform(lo, hi).bitPattern & 0xFFFF_0000)) }
    }

    // MARK: - Short convolution

    struct ConvCase {
        var channels: Int
        var k: Int
        var heads: Int
        var weight: [Double]
        var history: [Double]
        var xs: [[Double]]
        var taps: [[Double]]
    }

    /// Runs every step on the GPU, one command buffer each, and returns each
    /// step's output and the state after the last.
    static func runConv(_ ctx: MetalContext, _ kernels: Inkling2LayerKernels, _ c: ConvCase) throws
        -> (outs: [[Float]], state: [Float])
    {
        let state = try floats(ctx.device, c.history)
        let weight = try Buffers.bf16(ctx.device, c.weight)
        var outs: [[Float]] = []
        for step in c.xs.indices {
            let x = try Buffers.halves(ctx.device, c.xs[step])
            let taps: MTLBuffer? = try c.heads == 0 ? nil : Buffers.halves(ctx.device, c.taps[step])
            let out = try #require(Fp16Buffer.make(ctx.device, count: c.channels))
            try Buffers.run(ctx) { cmd in
                try kernels.encodeShortConv(
                    commandBuffer: cmd, x: x, state: state, weight: weight, taps: taps, out: out,
                    channels: c.channels, k: c.k, heads: c.heads)
            }
            outs.append(Fp16Buffer.read(out, count: c.channels))
        }
        return (outs, readFloats(state, c.history.count))
    }

    @Test func shortConvMatchesTheFixture() throws {
        let ctx = try MetalContext()
        let kernels = try Inkling2LayerKernels(context: ctx)
        for f in try Inkling2LayerRefTests.load().conv {
            let c = ConvCase(
                channels: f.channels, k: f.k, heads: f.heads, weight: f.weight,
                history: f.history, xs: f.x, taps: f.taps)
            let (outs, state) = try Self.runConv(ctx, kernels, c)
            for step in outs.indices {
                let r = Buffers.rel(outs[step], f.out[step])
                #expect(r < Tolerance.fp16Reduction, "conv \(f.name) step \(step): rel \(r)")
            }
            // The state holds inputs as they came: exact.
            #expect(state == f.history_after.map { Float($0) }, "conv \(f.name): state after")
        }
    }

    @Test(arguments: [0, 24])
    func shortConvMatchesTheReferenceAtSize(heads: Int) throws {
        var rng = SeedTree(0x1A_C1_19_03).key("inkling2-conv-\(heads)")
        let channels = 3072
        let k = 4
        let steps = 4
        let c = ConvCase(
            channels: channels, k: k, heads: heads,
            weight: Self.bfloat(&rng, channels * k, -0.5, 0.5),
            history: Self.half(&rng, channels * (k - 1), 1),
            xs: (0..<steps).map { _ in Self.half(&rng, channels, 1) },
            taps: heads == 0 ? [] : (0..<steps).map { _ in Self.half(&rng, heads * k, 0.5) })
        let ctx = try MetalContext()
        let (outs, state) = try Self.runConv(ctx, try Inkling2LayerKernels(context: ctx), c)
        var history = c.history
        for step in 0..<steps {
            let want = Inkling2LayerRef.shortConvStep(
                cur: c.xs[step], history: history, weight: c.weight, k: k,
                taps: heads == 0 ? nil : c.taps[step])
            let r = Buffers.rel(outs[step], want.out)
            #expect(r < Tolerance.fp16Reduction, "conv heads \(heads) step \(step): rel \(r)")
            history = want.history
        }
        #expect(state == history.map { Float($0) }, "conv heads \(heads): state after")
    }

    // MARK: - L2 clip

    static func runClip(
        _ ctx: MetalContext, _ kernels: Inkling2LayerKernels, x: [Double], scale: [Double]?,
        rows: Int, dim: Int, threshold: Double, mult: Double, inPlace: Bool
    ) throws -> [Float] {
        let xBuf = try Buffers.halves(ctx.device, x)
        let scaleBuf = try scale.map { try Buffers.bf16(ctx.device, $0) }
        let out: MTLBuffer = try inPlace ? xBuf : #require(Fp16Buffer.make(ctx.device, count: x.count))
        try Buffers.run(ctx) { cmd in
            try kernels.encodeL2Clip(
                commandBuffer: cmd, x: xBuf, scale: scaleBuf, out: out, rows: rows, dim: dim,
                threshold: Float(threshold), mult: Float(mult))
        }
        return Fp16Buffer.read(out, count: x.count)
    }

    @Test func l2ClipMatchesTheFixture() throws {
        let ctx = try MetalContext()
        let kernels = try Inkling2LayerKernels(context: ctx)
        for f in try Inkling2LayerRefTests.load().clip {
            let got = try Self.runClip(
                ctx, kernels, x: f.x, scale: f.scale, rows: f.heads, dim: f.dim,
                threshold: f.threshold, mult: f.mult, inPlace: false)
            let r = Buffers.rel(got, f.out)
            #expect(r < Tolerance.fp16Reduction, "clip \(f.name): rel \(r)")
        }
    }

    /// 27 rows: three full threadgroups and a partial one, written in place.
    @Test func l2ClipMatchesTheReferenceAtSize() throws {
        var rng = SeedTree(0x1A_C1_19_03).key("inkling2-clip")
        let rows = 27
        let dim = 128
        // Row norms from about 0.06 to 1.6 times the threshold: most rows are
        // left alone, the last several are clipped.
        let x = (0..<rows).flatMap { r in Self.half(&rng, dim, 0.2 + Float(r) * 0.2) }
        let scale = Self.bfloat(&rng, rows * dim, 0.5, 1.5)
        let threshold = 22.627416997969522  // qk_l2_clip_threshold
        let mult = 1.25
        let want = Inkling2LayerRef.l2Clip(x, scale: scale, dim: dim, threshold: threshold).map { $0 * mult }
        let ctx = try MetalContext()
        let got = try Self.runClip(
            ctx, try Inkling2LayerKernels(context: ctx), x: x, scale: scale, rows: rows, dim: dim,
            threshold: threshold, mult: mult, inPlace: true)
        let r = Buffers.rel(got, want)
        #expect(r < Tolerance.fp16Reduction, "clip [\(rows), \(dim)] in place: rel \(r)")
    }

    // MARK: - Depth mix

    static func runMix(
        _ ctx: MetalContext, _ kernels: Inkling2LayerKernels, states: [Double], queries: [Double],
        stateCount: Int, queryCount: Int, dim: Int
    ) throws -> [Float] {
        let s = try Buffers.halves(ctx.device, states)
        let q = try floats(ctx.device, queries)
        let out = try #require(Fp16Buffer.make(ctx.device, count: queryCount * dim))
        try Buffers.run(ctx) { cmd in
            try kernels.encodeDepthMix(
                commandBuffer: cmd, states: s, queries: q, out: out,
                stateCount: stateCount, queryCount: queryCount, dim: dim)
        }
        return Fp16Buffer.read(out, count: queryCount * dim)
    }

    @Test func depthMixMatchesTheFixture() throws {
        let ctx = try MetalContext()
        let kernels = try Inkling2LayerKernels(context: ctx)
        for f in try Inkling2LayerRefTests.load().mix {
            let got = try Self.runMix(
                ctx, kernels, states: f.state, queries: f.query,
                stateCount: f.states, queryCount: f.queries, dim: f.dim)
            let r = Buffers.rel(got, f.out)
            #expect(r < Tolerance.fp16Reduction, "mix \(f.name): rel \(r)")
        }
    }

    /// The hidden width (2304, nine strides of 256) and the most states.
    @Test func depthMixMatchesTheReferenceAtSize() throws {
        var rng = SeedTree(0x1A_C1_19_03).key("inkling2-mix")
        let dim = 2304
        let stateCount = Inkling2LayerKernels.mixMaxStates
        let queryCount = 3
        let states = (0..<stateCount).flatMap { s in Self.half(&rng, dim, 0.5 + Float(s) * 0.4) }
        let queries = (0..<(queryCount * dim)).map { _ in Double(rng.uniform(-2, 2)) }
        let want = Inkling2LayerRef.depthMix(states: states, queries: queries, dim: dim)
        let ctx = try MetalContext()
        let got = try Self.runMix(
            ctx, try Inkling2LayerKernels(context: ctx), states: states, queries: queries,
            stateCount: stateCount, queryCount: queryCount, dim: dim)
        let r = Buffers.rel(got, want)
        #expect(r < Tolerance.fp16Reduction, "mix \(stateCount) states x \(dim): rel \(r)")
    }

    // MARK: - Loop combine

    static func runCombine(
        _ ctx: MetalContext, _ kernels: Inkling2LayerKernels,
        cur: [Double], message: [Double], gainPre: [Double], forgetPre: [Double], inPlace: Bool
    ) throws -> [Float] {
        let c = try Buffers.halves(ctx.device, cur)
        let m = try Buffers.halves(ctx.device, message)
        let g = try Buffers.halves(ctx.device, gainPre)
        let f = try Buffers.halves(ctx.device, forgetPre)
        let out: MTLBuffer = try inPlace ? c : #require(Fp16Buffer.make(ctx.device, count: cur.count))
        try Buffers.run(ctx) { cmd in
            try kernels.encodeLoopCombine(
                commandBuffer: cmd, cur: c, message: m, gainPre: g, forgetPre: f, out: out,
                count: cur.count)
        }
        return Fp16Buffer.read(out, count: cur.count)
    }

    @Test func loopCombineMatchesTheFixture() throws {
        let f = try Inkling2LayerRefTests.load().combine
        let ctx = try MetalContext()
        let got = try Self.runCombine(
            ctx, try Inkling2LayerKernels(context: ctx), cur: f.cur, message: f.message,
            gainPre: f.gain_pre, forgetPre: f.forget_pre, inPlace: false)
        let r = Buffers.rel(got, f.out)
        #expect(r < Tolerance.fp16Reduction, "combine: rel \(r)")
    }

    /// 2304 + 5 elements: a partial threadgroup, written in place.
    @Test func loopCombineMatchesTheReferenceAtSize() throws {
        var rng = SeedTree(0x1A_C1_19_03).key("inkling2-combine")
        let n = 2309
        let cur = Self.half(&rng, n, 2)
        let message = Self.half(&rng, n, 2)
        let gainPre = Self.half(&rng, n, 3)
        let forgetPre = Self.half(&rng, n, 3)
        let want = Inkling2LayerRef.loopCombine(cur: cur, message: message, gainPre: gainPre, forgetPre: forgetPre)
        let ctx = try MetalContext()
        let got = try Self.runCombine(
            ctx, try Inkling2LayerKernels(context: ctx), cur: cur, message: message,
            gainPre: gainPre, forgetPre: forgetPre, inPlace: true)
        let r = Buffers.rel(got, want)
        #expect(r < Tolerance.fp16Reduction, "combine [\(n)] in place: rel \(r)")
    }
}
