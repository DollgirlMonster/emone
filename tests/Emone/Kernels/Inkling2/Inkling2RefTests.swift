import Foundation
import Testing
import EmoneValidationSupport

/// Holds `Inkling2Ref` (Swift) to the fixtures `benchmark/inkling2_fixtures.py`
/// writes from the numpy reference, so the Metal kernels can then be tested
/// against `Inkling2Ref` the way the int4 kernels are tested against
/// `DequantInt4GemvRef`. Loads no model.
///
/// Code points and dequantized weights must match exactly (they are exact
/// float32 values); reductions are compared with a relative bar, because the
/// fixture rounds a float64 sum once to float32.
@Suite struct Inkling2RefTests {

    // MARK: - Fixture loading

    static func load<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
        let url = try #require(
            Bundle.module.url(
                forResource: name, withExtension: "json", subdirectory: "Inkling2Fixtures"))
        return try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
    }

    static func bytes(_ hex: String) throws -> [UInt8] {
        let chars = Array(hex.utf8)
        try #require(chars.count % 2 == 0)
        var out = [UInt8]()
        out.reserveCapacity(chars.count / 2)
        var i = 0
        while i < chars.count {
            let byte = try #require(UInt8(String(decoding: chars[i..<(i + 2)], as: UTF8.self), radix: 16))
            out.append(byte)
            i += 2
        }
        return out
    }

    /// `max |a - b| / max(max |b|, floor)`.
    static func relError(_ a: [Double], _ b: [Double], floor: Double = 1e-6) -> Double {
        precondition(a.count == b.count)
        var diff = 0.0
        var norm = 0.0
        for i in a.indices {
            diff = max(diff, abs(a[i] - b[i]))
            norm = max(norm, abs(b[i]))
        }
        return diff / max(norm, floor)
    }

    static func f32(_ values: [Double]) -> [Double] { values.map { Double(Float($0)) } }

    struct Tables: Decodable {
        var e2m1: [Double]
        var e4m3fn: [Double?]
        var ue8m0: [Double?]
    }

    struct GemvFile: Decodable {
        struct Case: Decodable {
            var name: String
            var rows: Int
            var cols: Int
            var packed: String?
            var codes: String?
            var scales: String
            var amax: Float?
            var denominator: Float?
            var x: [Double]
            var w: [Double]
            var y: [Double]
        }
        var format: String
        var cases: [Case]
    }

    struct SituFile: Decodable {
        struct Case: Decodable {
            var beta: Double
            var linear_beta: Double
            var gate: [Double]
            var up: [Double]
            var out: [Double]
        }
        var cases: [Case]
    }

    struct MoEFile: Decodable {
        struct Token: Decodable {
            var x: [Double]
            var logits: [Double]
            var ids: [Int]
            var weights: [Double]
            var h: [Double]
            var expert_out: [Double]
            var y: [Double]
        }
        var format: String
        var hidden: Int
        var n_ff: Int
        var n_experts: Int
        var top_k: Int
        var route_scale: Double
        var situ_beta: Double
        var situ_linear_beta: Double
        var router_w: [Double]
        var router_bias: [Double]
        var w13: [String]
        var w13_scales: [String]
        var w2: [String]
        var w2_scales: [String]
        var w13_amax: [Float]?
        var w2_amax: [Float]?
        var denominator: Float?
        var tokens: [Token]
    }

    struct RouterFile: Decodable {
        struct Token: Decodable {
            var x: [Double]
            var logits: [Double]
            var ids: [Int]
            var weights: [Double]
        }
        var hidden: Int
        var n_experts: Int
        var top_k: Int
        var route_scale: Double
        var router_w: [Double]
        var router_bias: [Double]
        var tokens: [Token]
    }

    // MARK: - Code points

    @Test func codePointsMatchTheTables() throws {
        let t = try Self.load("tables", as: Tables.self)
        #expect(t.e2m1 == Inkling2Ref.e2m1)
        for code in 0...255 {
            let byte = UInt8(code)
            let e4m3 = Inkling2Ref.e4m3fn(byte)
            if let want = t.e4m3fn[code] {
                #expect(e4m3 == want, "E4M3FN 0x\(String(code, radix: 16))")
                #expect(e4m3.sign == want.sign, "E4M3FN sign 0x\(String(code, radix: 16))")
            } else {
                #expect(e4m3.isNaN, "E4M3FN 0x\(String(code, radix: 16)) is NaN")
            }
            let e8m0 = Inkling2Ref.ue8m0(byte)
            if let want = t.ue8m0[code] {
                #expect(e8m0 == want, "UE8M0 \(code)")
            } else {
                #expect(e8m0.isNaN, "UE8M0 \(code) is NaN")
            }
        }
    }

    // MARK: - Dequant and GEMV

    static func dequant(_ c: GemvFile.Case, format: String) throws -> [Double] {
        let scales = try bytes(c.scales)
        if format == "nvfp4" {
            let outer = try Inkling2Ref.nvfp4OuterScale(
                amax: try #require(c.amax), denominator: try #require(c.denominator))
            return try Inkling2Ref.dequantNVFP4(
                packed: try bytes(try #require(c.packed)), scales: scales,
                rows: c.rows, cols: c.cols, outerScale: outer)
        }
        return try Inkling2Ref.dequantMXFP8(
            codes: try bytes(try #require(c.codes)), scales: scales, rows: c.rows, cols: c.cols)
    }

    @Test(arguments: ["nvfp4_gemv", "mxfp8_gemv"])
    func dequantAndGemvMatchTheFixtures(file: String) throws {
        let doc = try Self.load(file, as: GemvFile.self)
        for c in doc.cases {
            let w = try Self.dequant(c, format: doc.format)
            // The fixture rounds w once to float32; so must we, and then the
            // two are the same number.
            #expect(Self.f32(w) == c.w, "\(file)/\(c.name): dequantized weight")
            let y = Inkling2Ref.gemv(w, rows: c.rows, cols: c.cols, x: c.x)
            #expect(Self.relError(y, c.y) < 1e-6, "\(file)/\(c.name): gemv")
        }
    }

    @Test func nvfp4NibbleOrderIsLowFirst() throws {
        // 0x21: column 0 is code 1 (0.5), column 1 is code 2 (1.0).
        var packed = [UInt8](repeating: 0, count: 8)
        packed[0] = 0x21
        let w = try Inkling2Ref.dequantNVFP4(
            packed: packed, scales: [0x38], rows: 1, cols: 16, outerScale: 1)
        #expect(w[0] == 0.5 && w[1] == 1.0)
    }

    @Test func formatsRejectWhatTheConverterRejects() throws {
        let packed = [UInt8](repeating: 0, count: 8)
        for bad: UInt8 in [0x80, 0xB8, 0x7F] {
            #expect(throws: Inkling2Ref.FormatError.self) {
                try Inkling2Ref.dequantNVFP4(
                    packed: packed, scales: [bad], rows: 1, cols: 16, outerScale: 1)
            }
        }
        var codes = [UInt8](repeating: 0, count: 32)
        #expect(throws: Inkling2Ref.FormatError.self) {
            try Inkling2Ref.dequantMXFP8(codes: codes, scales: [0xFF], rows: 1, cols: 32)
        }
        codes[3] = 0xFF
        #expect(throws: Inkling2Ref.FormatError.self) {
            try Inkling2Ref.dequantMXFP8(codes: codes, scales: [127], rows: 1, cols: 32)
        }
        #expect(throws: Inkling2Ref.FormatError.self) {
            try Inkling2Ref.nvfp4OuterScale(amax: -1, denominator: 1)
        }
    }

    // MARK: - situ and MoE

    @Test func situMatchesTheFixture() throws {
        let doc = try Self.load("situ", as: SituFile.self)
        for c in doc.cases {
            let out = zip(c.gate, c.up).map {
                Inkling2Ref.situ(gate: $0, up: $1, beta: c.beta, linearBeta: c.linear_beta)
            }
            #expect(
                Self.relError(out, c.out) < 1e-6,
                "situ beta \(c.beta) lb \(c.linear_beta)")
        }
    }

    static func experts(_ doc: MoEFile) throws -> [Inkling2Ref.Expert] {
        try (0..<doc.n_experts).map { e in
            let w13: [Double]
            let w2: [Double]
            if doc.format == "nvfp4" {
                let d = try #require(doc.denominator)
                w13 = try Inkling2Ref.dequantNVFP4(
                    packed: try bytes(doc.w13[e]), scales: try bytes(doc.w13_scales[e]),
                    rows: 2 * doc.n_ff, cols: doc.hidden,
                    outerScale: try Inkling2Ref.nvfp4OuterScale(
                        amax: try #require(doc.w13_amax)[e], denominator: d))
                w2 = try Inkling2Ref.dequantNVFP4(
                    packed: try bytes(doc.w2[e]), scales: try bytes(doc.w2_scales[e]),
                    rows: doc.hidden, cols: doc.n_ff,
                    outerScale: try Inkling2Ref.nvfp4OuterScale(
                        amax: try #require(doc.w2_amax)[e], denominator: d))
            } else {
                w13 = try Inkling2Ref.dequantMXFP8(
                    codes: try bytes(doc.w13[e]), scales: try bytes(doc.w13_scales[e]),
                    rows: 2 * doc.n_ff, cols: doc.hidden)
                w2 = try Inkling2Ref.dequantMXFP8(
                    codes: try bytes(doc.w2[e]), scales: try bytes(doc.w2_scales[e]),
                    rows: doc.hidden, cols: doc.n_ff)
            }
            let (gate, up) = Inkling2Ref.splitW13(w13, cols: doc.hidden)
            return Inkling2Ref.Expert(gate: gate, up: up, down: w2)
        }
    }

    @Test(arguments: ["moe_nvfp4", "moe_mxfp8"])
    func moeMatchesTheFixture(file: String) throws {
        let doc = try Self.load(file, as: MoEFile.self)
        let experts = try Self.experts(doc)
        let config = Inkling2Ref.MoEConfig(
            hidden: doc.hidden, nFF: doc.n_ff, topK: doc.top_k, routeScale: doc.route_scale,
            situBeta: doc.situ_beta, situLinearBeta: doc.situ_linear_beta)
        for (t, token) in doc.tokens.enumerated() {
            let r = Inkling2Ref.moe(
                x: token.x, routerW: doc.router_w, routerBias: doc.router_bias,
                experts: experts, config: config)
            #expect(r.ids == token.ids, "\(file) token \(t): routed experts")
            #expect(Self.relError(r.logits, token.logits) < 1e-6, "\(file) token \(t): logits")
            #expect(Self.relError(r.weights, token.weights) < 1e-6, "\(file) token \(t): weights")
            #expect(Self.relError(r.h.flatMap { $0 }, token.h) < 1e-6, "\(file) token \(t): h")
            #expect(
                Self.relError(r.expertOut.flatMap { $0 }, token.expert_out) < 1e-6,
                "\(file) token \(t): expert outputs")
            #expect(Self.relError(r.y, token.y) < 1e-6, "\(file) token \(t): y")
        }
    }

    @Test func routerMatchesTheFixture() throws {
        let doc = try Self.load("router", as: RouterFile.self)
        for (t, token) in doc.tokens.enumerated() {
            let logits = Inkling2Ref.gemv(doc.router_w, rows: doc.n_experts, cols: doc.hidden, x: token.x)
            let r = Inkling2Ref.route(
                logits: logits, bias: doc.router_bias, topK: doc.top_k, routeScale: doc.route_scale)
            #expect(Self.relError(logits, token.logits) < 1e-6, "router token \(t): logits")
            #expect(r.ids == token.ids, "router token \(t): ids")
            #expect(Self.relError(r.weights, token.weights) < 1e-6, "router token \(t): weights")
        }
    }
}
