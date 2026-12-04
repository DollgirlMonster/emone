import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

/// Holds the Inkling 2 expert kernels (`Metal/Inkling2/inkling2.metal`) to
/// `Inkling2Ref`, which `Inkling2RefTests` holds to the numpy ground truth.
///
/// Two sources of inputs: the JSON fixtures (small, chosen to hit every code,
/// scale corner and the nibble order), and seeded random weights at sizes
/// where every lane of a simdgroup does work, at offsets that are aligned but
/// not zero. Loads no model.
@Suite struct Inkling2ExpertKernelTests {

    typealias Fixtures = Inkling2RefTests

    // MARK: - Buffers

    static func buffer(_ device: MTLDevice, bytes: [UInt8], pad: Int = 0) throws -> MTLBuffer {
        let padded = [UInt8](repeating: 0, count: pad) + bytes
        return try #require(
            device.makeBuffer(bytes: padded, length: max(padded.count, 1), options: .storageModeShared))
    }

    static func buffer<T>(_ device: MTLDevice, values: [T]) throws -> MTLBuffer {
        let made = values.withUnsafeBytes { raw in
            raw.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
            }
        }
        return try #require(made)
    }

    static func halves(_ device: MTLDevice, _ values: [Double], pad: Int = 0) throws -> MTLBuffer {
        let h = [Float16](repeating: 0, count: pad) + values.map { Float16($0) }
        return try #require(Fp16Buffer.make(device, halves: h))
    }

    static func run(_ ctx: MetalContext, _ body: (MTLCommandBuffer) throws -> Void) throws {
        let cmd = try #require(ctx.queue.makeCommandBuffer())
        try body(cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        #expect(cmd.status == .completed, "command buffer: \(String(describing: cmd.error))")
    }

    static func rel(_ actual: [Float], _ reference: [Double]) -> Float {
        RelError.compute(actual: actual, reference: reference.map { Float($0) })
    }

    // MARK: - Random weights

    static func randomByte(_ rng: inout SplitMix64) -> UInt8 {
        UInt8(truncatingIfNeeded: rng.next())
    }

    /// Weight bytes for `rows x cols`: any NVFP4 nibble; E4M3 codes of either
    /// sign with magnitude in [0.125, 3.75], so sums stay well inside half.
    /// (The fixtures cover every code, including the extremes.)
    static func randomWeights(
        _ format: Inkling2ExpertFormat, rows: Int, cols: Int, rng: inout SplitMix64
    ) -> [UInt8] {
        (0..<(rows * format.rowBytes(cols: cols))).map { _ in
            let b = randomByte(&rng)
            return format == .nvfp4 ? b : (b & 0x80) | (0x20 + (b & 0x7F) % 0x28)
        }
    }

    /// Scales near 1, so no block drowns the rest: E4M3 in [0.5, 1.875],
    /// UE8M0 in 2^[-2, 2].
    static func randomScales(
        _ format: Inkling2ExpertFormat, rows: Int, cols: Int, rng: inout SplitMix64
    ) -> [UInt8] {
        (0..<(rows * format.scaleBytes(cols: cols))).map { _ in
            let r = randomByte(&rng)
            return format == .nvfp4 ? 0x30 + r % 0x10 : 125 + r % 5
        }
    }

    static func dequant(
        _ format: Inkling2ExpertFormat, weights: [UInt8], scales: [UInt8],
        rows: Int, cols: Int, outer: Float
    ) throws -> [Double] {
        switch format {
        case .nvfp4:
            return try Inkling2Ref.dequantNVFP4(
                packed: weights, scales: scales, rows: rows, cols: cols, outerScale: Double(outer))
        case .mxfp8:
            return try Inkling2Ref.dequantMXFP8(codes: weights, scales: scales, rows: rows, cols: cols)
        }
    }

    // MARK: - GEMV

    @Test(arguments: ["nvfp4_gemv", "mxfp8_gemv"])
    func gemvMatchesTheFixtures(file: String) throws {
        let doc = try Fixtures.load(file, as: Fixtures.GemvFile.self)
        let format = try #require(Inkling2ExpertFormat(rawValue: doc.format))
        let ctx = try MetalContext()
        let kernels = try Inkling2ExpertKernels(context: ctx)
        for c in doc.cases {
            let weights = try Fixtures.bytes(try #require(format == .nvfp4 ? c.packed : c.codes))
            var outer: Float = 1
            if format == .nvfp4 {
                outer = Float(
                    try Inkling2Ref.nvfp4OuterScale(
                        amax: try #require(c.amax), denominator: try #require(c.denominator)))
            }
            let y = try #require(Fp16Buffer.make(ctx.device, count: c.rows))
            try Self.run(ctx) { cmd in
                try kernels.encodeGEMV(
                    commandBuffer: cmd, format: format,
                    weights: try Self.buffer(ctx.device, bytes: weights),
                    scales: try Self.buffer(ctx.device, bytes: try Fixtures.bytes(c.scales)),
                    x: try Self.halves(ctx.device, c.x), y: y,
                    m: c.rows, n: c.cols, outer: outer)
            }
            let got = Fp16Buffer.read(y, count: c.rows)
            let r = Self.rel(got, c.y)
            #expect(r < Tolerance.fp16Reduction, "\(file)/\(c.name): rel \(r)")
        }
    }

    /// Real-sized rows (every lane busy, several blocks per lane), at offsets
    /// that are aligned but not zero, and a row count that is not a multiple
    /// of the eight rows a threadgroup covers.
    @Test(arguments: [
        (Inkling2ExpertFormat.nvfp4, 2304), (.nvfp4, 1152), (.mxfp8, 2304), (.mxfp8, 1152),
    ])
    func gemvMatchesTheReferenceAtSize(format: Inkling2ExpertFormat, cols: Int) throws {
        let rows = 67
        var rng = SeedTree(0x1A_C1_19_02).key("inkling2-gemv-\(format)-\(cols)")
        let weights = Self.randomWeights(format, rows: rows, cols: cols, rng: &rng)
        let scales = Self.randomScales(format, rows: rows, cols: cols, rng: &rng)
        let x = (0..<cols).map { _ in Double(Float16(rng.uniform(-1, 1))) }
        let outer: Float = format == .nvfp4 ? Float(3.25 / 2688.0) : 1
        let ref = Inkling2Ref.gemv(
            try Self.dequant(format, weights: weights, scales: scales, rows: rows, cols: cols, outer: outer),
            rows: rows, cols: cols, x: x)

        let ctx = try MetalContext()
        let kernels = try Inkling2ExpertKernels(context: ctx)
        let wPad = format.rowAlignment * 3
        let y = try #require(Fp16Buffer.make(ctx.device, count: rows + 5))
        try Self.run(ctx) { cmd in
            try kernels.encodeGEMV(
                commandBuffer: cmd, format: format,
                weights: try Self.buffer(ctx.device, bytes: weights, pad: wPad), weightsOffset: wPad,
                scales: try Self.buffer(ctx.device, bytes: scales, pad: 3), scalesOffset: 3,
                x: try Self.halves(ctx.device, x, pad: 4), xOffset: 8,
                y: y, yOffset: 10,
                m: rows, n: cols, outer: outer)
        }
        let got = Array(Fp16Buffer.read(y, count: rows + 5)[5...])
        let r = Self.rel(got, ref)
        #expect(r < Tolerance.fp16Reduction, "\(format) [\(rows), \(cols)]: rel \(r)")
    }

    // MARK: - Routed experts

    struct RoutedCase {
        var weights: Inkling2ExpertKernels.ExpertWeights
        var ids: [UInt32]
        var routeWeights: [Float]
        var x: [Double]
        var topK: Int
        var beta: Float
        var linearBeta: Float
    }

    /// Runs gate-up-situ then down-combine and returns `(h, y)`.
    static func runRouted(
        _ ctx: MetalContext, _ kernels: Inkling2ExpertKernels, _ c: RoutedCase
    ) throws -> (h: [Float], y: [Float]) {
        let w = c.weights
        let ids = try buffer(ctx.device, values: c.ids)
        let routeWeights = try buffer(ctx.device, values: c.routeWeights)
        let h = try #require(Fp16Buffer.make(ctx.device, count: c.topK * w.nFF))
        let y = try #require(Fp16Buffer.make(ctx.device, count: w.hidden))
        let x = try halves(ctx.device, c.x)
        try run(ctx) { cmd in
            try kernels.encodeGateUpSitu(
                commandBuffer: cmd, experts: w, ids: ids, topK: c.topK, x: x, h: h,
                situBeta: c.beta, situLinearBeta: c.linearBeta)
            try kernels.encodeDownCombine(
                commandBuffer: cmd, experts: w, ids: ids, weights: routeWeights,
                topK: c.topK, h: h, y: y)
        }
        return (Fp16Buffer.read(h, count: c.topK * w.nFF), Fp16Buffer.read(y, count: w.hidden))
    }

    @Test(arguments: ["moe_nvfp4", "moe_mxfp8"])
    func routedExpertsMatchTheFixture(file: String) throws {
        let doc = try Fixtures.load(file, as: Fixtures.MoEFile.self)
        let format = try #require(Inkling2ExpertFormat(rawValue: doc.format))
        let ctx = try MetalContext()
        let kernels = try Inkling2ExpertKernels(context: ctx)
        func outers(_ amax: [Float]?) throws -> [Float] {
            guard format == .nvfp4 else { return [Float](repeating: 1, count: doc.n_experts) }
            let d = try #require(doc.denominator)
            let values = try #require(amax)
            return try values.map { Float(try Inkling2Ref.nvfp4OuterScale(amax: $0, denominator: d)) }
        }
        let weights = Inkling2ExpertKernels.ExpertWeights(
            format: format,
            w13: try Self.buffer(ctx.device, bytes: try doc.w13.flatMap(Fixtures.bytes)),
            w13Scales: try Self.buffer(ctx.device, bytes: try doc.w13_scales.flatMap(Fixtures.bytes)),
            w2: try Self.buffer(ctx.device, bytes: try doc.w2.flatMap(Fixtures.bytes)),
            w2Scales: try Self.buffer(ctx.device, bytes: try doc.w2_scales.flatMap(Fixtures.bytes)),
            w13Outer: try Self.buffer(ctx.device, values: try outers(doc.w13_amax)),
            w2Outer: try Self.buffer(ctx.device, values: try outers(doc.w2_amax)),
            hidden: doc.hidden, nFF: doc.n_ff)
        for (t, token) in doc.tokens.enumerated() {
            let c = RoutedCase(
                weights: weights, ids: token.ids.map { UInt32($0) },
                routeWeights: token.weights.map { Float($0) }, x: token.x, topK: doc.top_k,
                beta: Float(doc.situ_beta), linearBeta: Float(doc.situ_linear_beta))
            let (h, y) = try Self.runRouted(ctx, kernels, c)
            let rh = Self.rel(h, token.h)
            let ry = Self.rel(y, token.y)
            #expect(rh < Tolerance.fp16Reduction, "\(file) token \(t): h rel \(rh)")
            #expect(ry < Tolerance.fp16ChainedReduction, "\(file) token \(t): y rel \(ry)")
        }
    }

    /// Random experts at a size where every lane works, top-k 8 of 10, in an
    /// unsorted id order, so the kernels must really index by `ids[k]`.
    @Test(arguments: Inkling2ExpertFormat.allCases)
    func routedExpertsMatchTheReferenceAtSize(format: Inkling2ExpertFormat) throws {
        let (hidden, nFF, nExperts) = (576, 288, 10)
        let ids: [Int] = [7, 2, 9, 0, 5, 3, 8, 1]
        var rng = SeedTree(0x1A_C1_19_02).key("inkling2-moe-\(format)")
        var w13: [UInt8] = []
        var s13: [UInt8] = []
        var w2: [UInt8] = []
        var s2: [UInt8] = []
        var experts: [Inkling2Ref.Expert] = []
        // amax / 2688 with amax in [20, 60]: weights of a few hundredths.
        let outer13 = (0..<nExperts).map { _ in rng.uniform(20, 60) / 2688 }
        let outer2 = (0..<nExperts).map { _ in rng.uniform(20, 60) / 2688 }
        for e in 0..<nExperts {
            let a = Self.randomWeights(format, rows: 2 * nFF, cols: hidden, rng: &rng)
            let sa = Self.randomScales(format, rows: 2 * nFF, cols: hidden, rng: &rng)
            let b = Self.randomWeights(format, rows: hidden, cols: nFF, rng: &rng)
            let sb = Self.randomScales(format, rows: hidden, cols: nFF, rng: &rng)
            w13 += a
            s13 += sa
            w2 += b
            s2 += sb
            let up13 = try Self.dequant(
                format, weights: a, scales: sa, rows: 2 * nFF, cols: hidden,
                outer: format == .nvfp4 ? outer13[e] : 1)
            let (gate, up) = Inkling2Ref.splitW13(up13, cols: hidden)
            let down = try Self.dequant(
                format, weights: b, scales: sb, rows: hidden, cols: nFF,
                outer: format == .nvfp4 ? outer2[e] : 1)
            experts.append(Inkling2Ref.Expert(gate: gate, up: up, down: down))
        }
        // MXFP8 has no outer scale, so its weights are ~2 rather than ~0.03;
        // scale x down so situ sees inputs of order 1 either way.
        let xScale: Float = format == .nvfp4 ? 1 : 0.05
        let x = (0..<hidden).map { _ in Double(Float16(rng.uniform(-xScale, xScale))) }
        let routeWeights = ids.map { _ in Double(Float(rng.uniform(0.2, 1.8))) }
        let (beta, lb) = (4.0, 8.0)

        var refH: [Double] = []
        var refY = [Double](repeating: 0, count: hidden)
        for (k, e) in ids.enumerated() {
            let g = Inkling2Ref.gemv(experts[e].gate, rows: nFF, cols: hidden, x: x)
            let u = Inkling2Ref.gemv(experts[e].up, rows: nFF, cols: hidden, x: x)
            let h = zip(g, u).map { Inkling2Ref.situ(gate: $0, up: $1, beta: beta, linearBeta: lb) }
            // The kernel hands h to the down projection as half; so must we.
            let hHalf = h.map { Double(Float16($0)) }
            let d = Inkling2Ref.gemv(experts[e].down, rows: hidden, cols: nFF, x: hHalf)
            for j in 0..<hidden { refY[j] += routeWeights[k] * d[j] }
            refH += h
        }

        let ctx = try MetalContext()
        let kernels = try Inkling2ExpertKernels(context: ctx)
        let weights = Inkling2ExpertKernels.ExpertWeights(
            format: format,
            w13: try Self.buffer(ctx.device, bytes: w13), w13Scales: try Self.buffer(ctx.device, bytes: s13),
            w2: try Self.buffer(ctx.device, bytes: w2), w2Scales: try Self.buffer(ctx.device, bytes: s2),
            w13Outer: try Self.buffer(ctx.device, values: outer13),
            w2Outer: try Self.buffer(ctx.device, values: outer2),
            hidden: hidden, nFF: nFF)
        let c = RoutedCase(
            weights: weights, ids: ids.map { UInt32($0) },
            routeWeights: routeWeights.map { Float($0) }, x: x, topK: ids.count,
            beta: Float(beta), linearBeta: Float(lb))
        let (h, y) = try Self.runRouted(ctx, kernels, c)
        let rh = Self.rel(h, refH)
        let ry = Self.rel(y, refY)
        #expect(rh < Tolerance.fp16Reduction, "\(format): h rel \(rh)")
        #expect(ry < Tolerance.fp16ChainedReduction, "\(format): y rel \(ry)")
        // Not vacuous: situ saw both signs and was not saturated flat.
        #expect(refH.contains { $0 > 0.01 } && refH.contains { $0 < -0.01 }, "\(format): h range")
    }
}
