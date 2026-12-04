import EmoneValidationSupport
import Foundation
import Testing

@testable import Emone

/// A CPU forward of Inkling 2 in Swift over an `Inkling2Snapshot`: one token
/// at a time, every layer visit of `Inkling2Schedule`, in `Double`.
///
/// A line-for-line port of `benchmark/inkling2_forward.py`, `Model`, built
/// from the Swift references (`Inkling2LayerRef`, `Inkling2Ref`), which are
/// held to the numpy ones by their own tests. Where numpy rounds to float32
/// (each `mv`, the experts) this rounds too, so the two agree to float32
/// accumulation order. `Inkling2CPUForwardTests` holds it to `forward.json`.
///
/// It exists to be the oracle the GPU forward is checked against, visit by
/// visit, with every slot's KV and conv state open to inspection. It keeps
/// every expert it dequantizes, so it is for the synthetic snapshot, not the
/// real one.
final class Inkling2CPUForward {
    typealias Stream = Inkling2Schedule.Stream
    typealias L = Inkling2LayerRef
    typealias Q = Inkling2Ref

    struct Slot {
        /// `[t, kvHeads, headDim]`, row 0 at position 0.
        var keys: [Double] = []
        var values: [Double] = []
        /// `[channels, k-1]`, oldest first, for the four convolutions.
        var k: [Double]
        var v: [Double]
        var attn: [Double]
        var ffn: [Double]
    }

    let s: Inkling2Snapshot
    let c: Inkling2Config
    let schedule: Inkling2Schedule
    private(set) var slots: [Slot]
    private(set) var pos = 0
    /// The last token's named states.
    private(set) var states: [Stream: [Double]] = [:]
    /// The experts each visit of the last token chose, by visit.
    private(set) var chosen: [Int: [Int]] = [:]
    private var widened: [String: [Double]] = [:]
    private var experts: [Int: Q.Expert] = [:]

    init(_ snapshot: Inkling2Snapshot) {
        s = snapshot
        c = snapshot.config
        schedule = Inkling2Schedule(snapshot.config)
        let k1 = c.convKernel - 1
        let slot = Slot(
            k: .init(repeating: 0, count: c.kvDim * k1), v: .init(repeating: 0, count: c.kvDim * k1),
            attn: .init(repeating: 0, count: c.hidden * k1), ffn: .init(repeating: 0, count: c.hidden * k1))
        slots = Array(repeating: slot, count: c.visits)
    }

    // MARK: - Pieces

    static func f32(_ x: Double) -> Double { Double(Float(x)) }

    func vec(_ name: String) throws -> [Double] {
        if let v = widened[name] { return v }
        let v = try s.floats(name).map(Double.init)
        widened[name] = v
        return v
    }

    /// `W x` as numpy's float32 product: inputs and result rounded to float32.
    func mv(_ name: String, _ x: [Double]) throws -> [Double] {
        let w = try vec(name)
        precondition(w.count % x.count == 0, "\(name): \(w.count) does not take \(x.count)")
        let x32 = x.map(Self.f32)
        return Q.gemv(w, rows: w.count / x.count, cols: x.count, x: x32).map(Self.f32)
    }

    func norm(_ name: String, _ x: [Double]) throws -> [Double] {
        zip(L.rmsNorm(x, eps: c.rmsEps), try vec(name)).map { $0 * $1 }
    }

    func expert(layer: Int, _ e: Int) throws -> Q.Expert {
        let key = layer * c.experts + e
        if let cached = experts[key] { return cached }
        var mats: [[Double]] = []
        for w in ["w13", "w2"] {
            let name = "layers.\(layer).experts.\(w)"
            let t = try s.tensor(name)
            let raw = try s.bytes(name)
            let scaleRaw = try s.bytes(name + "_scale")
            let rows = t.shape[1]
            let perExpert = t.length / t.shape[0]
            let scalesPerExpert = scaleRaw.count / t.shape[0]
            let codes = Array(raw[(e * perExpert)..<((e + 1) * perExpert)])
            let scales = Array(scaleRaw[(e * scalesPerExpert)..<((e + 1) * scalesPerExpert)])
            let m: [Double]
            if s.tensors[name + "_outer"] != nil {
                let outer = Double(try s.floats(name + "_outer")[e])
                m = try Q.dequantNVFP4(
                    packed: codes, scales: scales, rows: rows, cols: t.shape[2] * 2, outerScale: outer)
            } else {
                m = try Q.dequantMXFP8(codes: codes, scales: scales, rows: rows, cols: t.shape[2])
            }
            mats.append(m.map(Self.f32))
        }
        let (gate, up) = Q.splitW13(mats[0], cols: c.hidden)
        let out = Q.Expert(gate: gate, up: up, down: mats[1])
        experts[key] = out
        return out
    }

    func moe(layer: Int, visit: Int, _ x: [Double]) throws -> [Double] {
        let p = "layers.\(layer)."
        let (ids, weights) = Q.route(
            logits: try mv(p + "router", x), bias: try vec(p + "router_bias"),
            topK: c.topK, routeScale: c.routeScale)
        chosen[visit] = ids
        let x32 = x.map(Self.f32)
        var y = [Double](repeating: 0, count: c.hidden)
        for (e, w) in zip(ids, weights) {
            let ex = try expert(layer: layer, e)
            let g = Q.gemv(ex.gate, rows: c.expertWidth, cols: c.hidden, x: x32).map(Self.f32)
            let u = Q.gemv(ex.up, rows: c.expertWidth, cols: c.hidden, x: x32).map(Self.f32)
            let h = zip(g, u).map {
                Self.f32(Q.situ(gate: $0, up: $1, beta: c.situBeta, linearBeta: c.situLinearBeta))
            }
            let out = Q.gemv(ex.down, rows: c.hidden, cols: c.expertWidth, x: h).map(Self.f32)
            for i in 0..<c.hidden { y[i] += w * out[i] }
        }
        return y
    }

    /// The loop controller: `numpy inkling2_layer_ref.loop_control`.
    func control(layer: Int, _ which: String, cur: [Double], message: [Double]) throws -> [Double] {
        let p = "layers.\(layer).loop.\(which)."
        let n = cur.count
        let down = try vec(p + "down")
        let rank = down.count / (2 * n)
        let gate = Q.gemv(
            down, rows: rank, cols: 2 * n,
            x: L.rmsNorm(cur, eps: L.controlEps) + L.rmsNorm(message, eps: L.controlEps))
        return L.loopCombine(
            cur: cur, message: message,
            gainPre: Q.gemv(try vec(p + "gain"), rows: n, cols: rank, x: gate),
            forgetPre: Q.gemv(try vec(p + "forget"), rows: n, cols: rank, x: gate))
    }

    // MARK: - A visit

    func attentionInputs(_ v: Inkling2Schedule.Visit, messages: [[Double]]?) throws -> [[Double]] {
        let p = "layers.\(v.layer)."
        let cur = try state(v.input)
        var inputs = [cur, cur, cur]
        if let mix = v.attnMix {
            let mixed = L.depthMix(
                states: try mix.flatMap(state), queries: try vec(p + "attn_query"), dim: c.hidden)
            let q = (0..<(mixed.count / c.hidden)).map { Array(mixed[($0 * c.hidden)..<(($0 + 1) * c.hidden)]) }
            inputs = v.local ? [q[0], q[0], q[0]] : [q[0], q[1], q[2]]
        }
        if let messages {
            let mixed = inputs
            inputs = try zip(["attn", "k", "v"], mixed.indices).map { which, j in
                try control(layer: v.layer, which, cur: mixed[j], message: messages[j])
            }
        }
        if v.local {
            return try inputs.map { try norm(p + "attn_norm", $0) }
        }
        return try zip(["q_norm", "k_norm", "v_norm"], inputs).map { try norm(p + $0, $1) }
    }

    func attention(_ v: Inkling2Schedule.Visit, inputs: [[Double]]) throws -> [Double] {
        let p = "layers.\(v.layer).attn."
        let (h, kv, d, k) = (c.heads, c.kvHeads, c.headDim, c.convKernel)
        var slot = slots[v.slot]
        let kTaps: [Double]? = try v.local ? nil : mv(p + "k_conv_proj", inputs[1])
        let vTaps: [Double]? = try v.local ? nil : mv(p + "v_conv_proj", inputs[2])
        let kConv = L.shortConvStep(
            cur: try mv(p + "wk", inputs[1]), history: slot.k, weight: try vec(p + "k_conv"), k: k, taps: kTaps)
        let vConv = L.shortConvStep(
            cur: try mv(p + "wv", inputs[2]), history: slot.v, weight: try vec(p + "v_conv"), k: k, taps: vTaps)
        slot.k = kConv.history
        slot.v = vConv.history
        var q = L.l2Clip(
            try mv(p + "wq", inputs[0]), scale: try vec(p + "q_clip_scale"), dim: d, threshold: c.qkClip)
        let key = L.l2Clip(kConv.out, scale: nil, dim: d, threshold: c.qkClip)
        let value = (0..<kv).flatMap { L.rmsNorm(Array(vConv.out[($0 * d)..<(($0 + 1) * d)]), eps: c.rmsEps) }
        var r = L.l2Clip(
            try mv(p + "wr", inputs[0]), scale: try vec(p + "rel_clip_scale"), dim: c.dRel,
            threshold: c.relClip)
        if !v.local {
            let tau = L.logScale(pos: pos, floor: c.logScaleFloor, alpha: c.logScaleAlpha)
            q = q.map { $0 * tau }
            r = r.map { $0 * tau }
        }
        slot.keys += key
        slot.values += value
        let extent = v.local ? c.window : c.relExtent
        var out = L.attentionStep(
            q: q, keys: slot.keys, values: slot.values, firstPos: 0, pos: pos, r: r,
            relTable: Array(try vec(p + "rel_table").prefix(extent * c.dRel)),
            sinks: try mv(p + "sink", inputs[0]), window: v.local ? c.window : nil, extent: extent,
            kvHeads: kv)
        precondition(out.count == h * d)
        out = L.gate(out, gatePre: try mv(p + "gate", inputs[0]))
        let post = L.shortConvStep(
            cur: try mv(p + "wo", out), history: slot.attn,
            weight: try vec("layers.\(v.layer).attn_post_conv"), k: k, taps: nil)
        slot.attn = post.history
        slots[v.slot] = slot
        return post.out
    }

    func state(_ stream: Stream) throws -> [Double] {
        guard let x = states[stream] else {
            throw Inkling2Snapshot.Invalid(reason: "the schedule reads \(stream) before it is written")
        }
        return x
    }

    func visit(_ v: Inkling2Schedule.Visit) throws {
        let p = "layers.\(v.layer)."
        var messages: [[Double]]?
        if let bank = v.messages {
            let mixed = L.depthMix(
                states: try bank.flatMap(state), queries: try vec(p + "loop.msg_query"), dim: c.hidden)
            messages = (0..<(mixed.count / c.hidden)).map {
                Array(mixed[($0 * c.hidden)..<(($0 + 1) * c.hidden)])
            }
        }
        let inputs = try attentionInputs(v, messages: messages)
        let attn = try attention(v, inputs: inputs)
        let mid = try v.blockStart ? attn : zip(state(v.input), attn).map { $0 + $1 }
        states[.mid(v.visit)] = mid
        var x = L.depthMix(states: try v.ffnMix.flatMap(state), queries: try vec(p + "ffn_query"), dim: c.hidden)
        if let messages {
            x = try control(layer: v.layer, "mlp", cur: x, message: messages[3])
        }
        let y = L.shortConvStep(
            cur: try moe(layer: v.layer, visit: v.visit, try norm(p + "ffn_norm", x)),
            history: slots[v.slot].ffn, weight: try vec(p + "ffn_post_conv"), k: c.convKernel, taps: nil)
        slots[v.slot].ffn = y.history
        states[.out(v.visit)] = zip(mid, y.out).map { $0 + $1 }
    }

    // MARK: - A token

    /// Feeds one token at the next position; returns the logits for the next one.
    func step(_ token: Int) throws -> [Double] {
        guard (0..<c.vocabUnpadded).contains(token) else {
            throw Inkling2Snapshot.Invalid(reason: "token \(token) is outside the vocabulary of \(c.vocabUnpadded)")
        }
        states = [.embed: try norm("embed_norm", try s.row("embed", token).map(Double.init))]
        chosen = [:]
        for v in schedule.visits {
            try visit(v)
        }
        let x = L.depthMix(
            states: try schedule.outputMix.flatMap(state), queries: try vec("output_query"), dim: c.hidden)
        let logits = try mv("unembed", try norm("norm", x))
        pos += 1
        return logits.prefix(c.vocabUnpadded).map { c.finalSoftcap * tanh($0 / c.finalSoftcap) }
    }
}

/// Holds `Inkling2CPUForward` to `forward.json`, the numpy forward on the same
/// snapshot: every named state of every token, and the logits. The tolerance
/// is what float32 against float64 accumulation alone moves the numpy forward
/// on this snapshot (3e-4 at worst in a state, 6e-5 in a logit, measured
/// 2026-12-04), with room; a wiring mistake moves them by whole units.
@Suite struct Inkling2CPUForwardTests {

    static func close(_ got: [Double], _ want: [Float], tolerance: Double) -> Bool {
        got.count == want.count
            && zip(got, want).allSatisfy { abs($0 - Double($1)) <= tolerance * max(1, abs(Double($1))) }
    }

    @Test func matchesTheNumpyForwardStateByState() throws {
        let forward = try Inkling2SnapshotTests.forward()
        let model = Inkling2CPUForward(try Inkling2Snapshot(root: Inkling2SnapshotTests.fixtureRoot()))
        for (i, step) in forward.steps.enumerated() {
            let logits = try model.step(step.token)
            #expect(model.states.count == step.states.count, "token \(i): state count")
            for v in model.schedule.visits {
                for stream in [Inkling2Schedule.Stream.mid(v.visit), .out(v.visit)] {
                    let want = try #require(step.states[stream.description], "token \(i): no \(stream)")
                    let got = try #require(model.states[stream])
                    #expect(
                        Self.close(got, want, tolerance: 2e-3),
                        "token \(i), \(stream) (layer \(v.layer), slot \(v.slot)): first \(got.prefix(3)) vs \(want.prefix(3))")
                }
            }
            #expect(
                Self.close(logits, step.logits, tolerance: 5e-4),
                "token \(i) logits: first \(logits.prefix(4)) vs \(step.logits.prefix(4))")
            let greedy = logits.indices.max { logits[$0] < logits[$1] }
            let numpyGreedy = step.logits.indices.max { step.logits[$0] < step.logits[$1] }
            #expect(greedy == numpyGreedy, "token \(i): greedy token")
        }
        #expect(model.pos == forward.steps.count)
        #expect(model.slots.allSatisfy { $0.keys.count == forward.steps.count * model.c.kvDim })
    }

    @Test func refusesATokenOutsideTheVocabulary() throws {
        let model = Inkling2CPUForward(try Inkling2Snapshot(root: Inkling2SnapshotTests.fixtureRoot()))
        #expect(throws: Inkling2Snapshot.Invalid.self) { try model.step(37) }
        #expect(throws: Inkling2Snapshot.Invalid.self) { try model.step(-1) }
    }
}
