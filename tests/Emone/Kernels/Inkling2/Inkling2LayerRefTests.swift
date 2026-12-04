import Foundation
import Testing
import EmoneValidationSupport

/// Holds `Inkling2LayerRef` (Swift) to `layer_ops.json`, which
/// `benchmark/inkling2_layer_fixtures.py` writes from the numpy reference, so
/// the layer kernels can be tested against either. Loads no model.
///
/// The fixture rounds a float64 result once to float32, so each output is
/// compared with a relative bar of 1e-6.
@Suite struct Inkling2LayerRefTests {

    typealias Fixtures = Inkling2RefTests

    struct LayerOps: Decodable {
        struct Conv: Decodable {
            var name: String
            var channels: Int
            var k: Int
            var heads: Int
            var weight: [Double]
            var history: [Double]
            /// One input per step.
            var x: [[Double]]
            /// One `heads x k` per step; empty when `heads` is 0.
            var taps: [[Double]]
            var out: [[Double]]
            var history_after: [Double]
        }
        struct Clip: Decodable {
            var name: String
            var heads: Int
            var dim: Int
            var threshold: Double
            var mult: Double
            var x: [Double]
            var scale: [Double]?
            var out: [Double]
        }
        struct Mix: Decodable {
            var name: String
            var states: Int
            var queries: Int
            var dim: Int
            var state: [Double]
            var query: [Double]
            var out: [Double]
        }
        struct Combine: Decodable {
            var dim: Int
            var cur: [Double]
            var message: [Double]
            var gain_pre: [Double]
            var forget_pre: [Double]
            var out: [Double]
        }
        var conv: [Conv]
        var clip: [Clip]
        var mix: [Mix]
        var combine: Combine
    }

    static func load() throws -> LayerOps {
        try Fixtures.load("layer_ops", as: LayerOps.self)
    }

    static let bar = 1e-6

    @Test func shortConvMatchesTheFixture() throws {
        let doc = try Self.load()
        #expect(doc.conv.map(\.name) == ["static", "dynamic"])
        for c in doc.conv {
            var history = c.history
            for step in c.x.indices {
                let taps = c.heads == 0 ? nil : c.taps[step]
                let (out, next) = Inkling2LayerRef.shortConvStep(
                    cur: c.x[step], history: history, weight: c.weight, k: c.k, taps: taps)
                let r = Fixtures.relError(out, c.out[step])
                #expect(r < Self.bar, "conv \(c.name) step \(step): rel \(r)")
                history = next
            }
            #expect(Fixtures.f32(history) == c.history_after, "conv \(c.name): state after")
        }
    }

    @Test func l2ClipMatchesTheFixture() throws {
        let doc = try Self.load()
        #expect(doc.clip.map(\.name) == ["q", "k", "r"])
        for c in doc.clip {
            let out = Inkling2LayerRef.l2Clip(c.x, scale: c.scale, dim: c.dim, threshold: c.threshold)
                .map { $0 * c.mult }
            let r = Fixtures.relError(out, c.out)
            #expect(r < Self.bar, "clip \(c.name): rel \(r)")
        }
    }

    @Test func depthMixMatchesTheFixture() throws {
        let doc = try Self.load()
        #expect(doc.mix.map(\.name) == ["first-block", "swa", "global"])
        for c in doc.mix {
            let out = Inkling2LayerRef.depthMix(states: c.state, queries: c.query, dim: c.dim)
            #expect(out.count == c.queries * c.dim)
            let r = Fixtures.relError(out, c.out)
            #expect(r < Self.bar, "mix \(c.name): rel \(r)")
        }
    }

    @Test func loopCombineMatchesTheFixture() throws {
        let c = try Self.load().combine
        let out = Inkling2LayerRef.loopCombine(
            cur: c.cur, message: c.message, gainPre: c.gain_pre, forgetPre: c.forget_pre)
        let r = Fixtures.relError(out, c.out)
        #expect(r < Self.bar, "combine: rel \(r)")
    }

    @Test func logScaleIsFlatBeforeTheFloor() {
        for pos in 0..<128 {
            #expect(Inkling2LayerRef.logScale(pos: pos, floor: 128, alpha: 0.5) == 1)
        }
        let got = Inkling2LayerRef.logScale(pos: 2717, floor: 1000, alpha: 0.25)
        #expect(abs(got - (1 + 0.25 * log(2.718))) < 1e-12)
    }
}
