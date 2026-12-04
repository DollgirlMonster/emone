import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

/// Holds the Inkling 2 decode attention kernel
/// (`Metal/Inkling2/inkling2_attention.metal`) to `attention.json` and to
/// `Inkling2LayerRef.attentionStep`, which `Inkling2LayerRefTests` holds to the
/// numpy ground truth.
///
/// The fixtures use the model's head and relative-query widths with fewer
/// heads and a short extent; the seeded cases use the model's 24 query and 8
/// KV heads, its extent and window of 1024, and more keys than either, so the
/// window and the end of the bias table both bite. Loads no model.
@Suite struct Inkling2AttentionKernelTests {

    typealias Buffers = Inkling2ExpertKernelTests
    typealias Layer = Inkling2LayerKernelTests

    struct Case {
        var shape: Inkling2AttentionKernels.Shape
        var q: [Double]
        var keys: [Double]
        var values: [Double]
        var r: [Double]
        var relTable: [Double]
        var sinks: [Double]
        var gatePre: [Double]?
    }

    static func run(_ ctx: MetalContext, _ kernels: Inkling2AttentionKernels, _ c: Case) throws -> [Float] {
        let n = c.shape.heads * Inkling2AttentionKernels.headDim
        let out = try #require(Fp16Buffer.make(ctx.device, count: n))
        let q = try Buffers.halves(ctx.device, c.q)
        let keys = try Buffers.halves(ctx.device, c.keys)
        let values = try Buffers.halves(ctx.device, c.values)
        let r = try Buffers.halves(ctx.device, c.r)
        let table = try Layer.floats(ctx.device, c.relTable)
        let sinks = try Buffers.halves(ctx.device, c.sinks)
        let gate = try c.gatePre.map { try Buffers.halves(ctx.device, $0) }
        try Buffers.run(ctx) { cmd in
            try kernels.encodeDecode(
                commandBuffer: cmd, q: q, keys: keys, values: values, r: r, relTable: table,
                sinks: sinks, gatePre: gate, out: out, shape: c.shape)
        }
        return Fp16Buffer.read(out, count: n)
    }

    static func want(_ c: Case) -> [Double] {
        let s = c.shape
        let out = Inkling2LayerRef.attentionStep(
            q: c.q, keys: c.keys, values: c.values, firstPos: s.firstPos, pos: s.pos, r: c.r,
            relTable: c.relTable, sinks: c.sinks, window: s.window, extent: s.extent, kvHeads: s.kvHeads)
        return c.gatePre.map { Inkling2LayerRef.gate(out, gatePre: $0) } ?? out
    }

    @Test func decodeMatchesTheFixture() throws {
        let ctx = try MetalContext()
        let kernels = try Inkling2AttentionKernels(context: ctx)
        for f in try Inkling2LayerRefTests.loadAttention() {
            #expect(f.dim == Inkling2AttentionKernels.headDim)
            let shape = Inkling2AttentionKernels.Shape(
                heads: f.heads, kvHeads: f.kv_heads, relDim: f.d_rel, extent: f.extent,
                keys: f.keys_count, firstPos: f.first_pos, pos: f.pos,
                window: f.window == 0 ? nil : f.window)
            var c = Case(
                shape: shape, q: f.q, keys: f.keys, values: f.values, r: f.r, relTable: f.rel_table,
                sinks: f.sinks, gatePre: nil)
            let plain = try Self.run(ctx, kernels, c)
            let r = Buffers.rel(plain, f.out)
            #expect(r < Tolerance.fp16Reduction, "attention \(f.name): rel \(r)")
            c.gatePre = f.gate_pre
            let gated = try Self.run(ctx, kernels, c)
            let g = Buffers.rel(gated, f.gated)
            #expect(g < Tolerance.fp16Reduction, "attention \(f.name) gated: rel \(g)")
        }
    }

    /// The sizes of a decode step deep into a long context. Local: the window
    /// cuts the oldest 76 of 1100 keys, and every visible key has a bias.
    /// Global: every key is visible, the oldest 76 past the bias table. Three
    /// keys: five of the eight simdgroups have nothing to do.
    @Test(arguments: [("local", 1100), ("global", 1100), ("three-keys", 3)])
    func decodeMatchesTheReferenceAtSize(name: String, keys: Int) throws {
        var rng = SeedTree(0x1A_C1_19_03).key("inkling2-attention-\(name)")
        let (heads, kvHeads, relDim, d) = (24, 8, 16, Inkling2AttentionKernels.headDim)
        let firstPos = 4000
        let shape = Inkling2AttentionKernels.Shape(
            heads: heads, kvHeads: kvHeads, relDim: relDim, extent: 1024, keys: keys,
            firstPos: firstPos, pos: firstPos + keys - 1, window: name == "local" ? 1024 : nil)
        // Scores spread over about one unit, most of it from the bias.
        let c = Case(
            shape: shape,
            q: Layer.half(&rng, heads * d, 0.8),
            keys: Layer.half(&rng, keys * kvHeads * d, 0.8),
            values: Layer.half(&rng, keys * kvHeads * d, 1),
            r: Layer.half(&rng, heads * relDim, 1),
            relTable: (0..<(1024 * relDim)).map { _ in Double(rng.uniform(-1, 1)) },
            sinks: Layer.half(&rng, heads, 3),
            gatePre: name == "global" ? Layer.half(&rng, heads * d, 3) : nil)
        let ctx = try MetalContext()
        let got = try Self.run(ctx, try Inkling2AttentionKernels(context: ctx), c)
        let r = Buffers.rel(got, Self.want(c))
        #expect(r < Tolerance.fp16Reduction, "attention \(name), \(keys) keys: rel \(r)")
    }
}
