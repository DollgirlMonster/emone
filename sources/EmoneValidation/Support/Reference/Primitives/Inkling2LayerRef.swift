import Foundation

/// CPU reference for the Inkling 2 layer operations emone does not have yet,
/// one token at a time: the L2 clip on Q, K and the relative query, the
/// log-scaled positions, the depth mix ("block attention residuals"), the
/// short convolution with its state, the loop controller, and one query
/// token of attention with its relative bias, sink and output gate.
///
/// Mirrors `benchmark/inkling2_layer_ref.py`, which is the ground truth and
/// says where each definition comes from (llama.cpp's graph for the model).
/// `Inkling2LayerRefTests` holds this file to the fixtures written from it.
/// Everything runs in `Double`.
public enum Inkling2LayerRef {
    public static let mixEps = 1e-6
    public static let controlEps = 1e-6

    public static func rmsNorm(_ x: [Double], eps: Double) -> [Double] {
        let meanSquare = x.reduce(0) { $0 + $1 * $1 } / Double(x.count)
        let inv = 1 / (meanSquare + eps).squareRoot()
        return x.map { $0 * inv }
    }

    /// Each row of `x` (`rows x dim`, row-major), times `scale` if given, to an
    /// L2 norm of at most `threshold`: `t * x / max(|x|, t)`.
    public static func l2Clip(_ x: [Double], scale: [Double]?, dim: Int, threshold: Double) -> [Double] {
        precondition(x.count % dim == 0 && (scale?.count ?? x.count) == x.count, "l2Clip shape")
        precondition(threshold.isFinite && threshold > 0, "l2Clip threshold")
        let scaled = scale.map { s in zip(x, s).map { $0 * $1 } } ?? x
        var out = [Double](repeating: 0, count: x.count)
        for row in 0..<(x.count / dim) {
            let r = (row * dim)..<((row + 1) * dim)
            let norm = scaled[r].reduce(0) { $0 + $1 * $1 }.squareRoot()
            let k = threshold / max(norm, threshold)
            for i in r { out[i] = scaled[i] * k }
        }
        return out
    }

    /// `1 + alpha * log(max(1, (pos + 1) / floor))`.
    public static func logScale(pos: Int, floor: Int, alpha: Double) -> Double {
        precondition(floor > 0 && alpha >= 0, "logScale parameters")
        return 1 + alpha * log(max(1, Double(pos + 1) / Double(floor)))
    }

    /// `states` (`count x dim`, raw) mixed by each of `queries` (`q x dim`);
    /// returns `q x dim`, a mix of the RMS-normalized states.
    public static func depthMix(states: [Double], queries: [Double], dim: Int) -> [Double] {
        precondition(states.count % dim == 0 && queries.count % dim == 0, "depthMix shape")
        let normed = (0..<(states.count / dim)).map {
            rmsNorm(Array(states[($0 * dim)..<(($0 + 1) * dim)]), eps: mixEps)
        }
        var out: [Double] = []
        for q in 0..<(queries.count / dim) {
            let query = queries[(q * dim)..<((q + 1) * dim)]
            let scores = normed.map { s in
                zip(query, s).reduce(0) { $0 + $1.0 * $1.1 } / Double(dim).squareRoot()
            }
            let top = scores.max() ?? 0
            let e = scores.map { exp($0 - top) }
            let sum = e.reduce(0, +)
            var mixed = [Double](repeating: 0, count: dim)
            for (w, s) in zip(e, normed) {
                for i in 0..<dim { mixed[i] += w / sum * s[i] }
            }
            out += mixed
        }
        return out
    }

    /// One token of the short convolution. `history` is `channels x (k-1)`,
    /// oldest first; `weight` is `channels x k`, tap 0 the oldest input;
    /// `taps` is `heads x k` or nil, lag 0 the newest input, channel `c` in
    /// head `c / (channels / heads)`. Returns the output and the new history.
    public static func shortConvStep(
        cur: [Double], history: [Double], weight: [Double], k: Int, taps: [Double]?
    ) -> (out: [Double], history: [Double]) {
        let channels = cur.count
        precondition(history.count == channels * (k - 1) && weight.count == channels * k, "conv shape")
        let heads = taps.map { $0.count / k } ?? 0
        precondition(taps == nil || (heads > 0 && channels % heads == 0), "conv taps shape")
        var out = [Double](repeating: 0, count: channels)
        var newHistory = [Double](repeating: 0, count: history.count)
        for c in 0..<channels {
            let window = Array(history[(c * (k - 1))..<((c + 1) * (k - 1))]) + [cur[c]]
            var conv = 0.0
            for i in 0..<k { conv += window[i] * weight[c * k + i] }
            if let taps {
                let head = c / (channels / heads)
                for lag in 0..<k { conv += window[k - 1 - lag] * taps[head * k + lag] }
            }
            out[c] = (cur[c] + conv) / Double((taps == nil ? 1 : 2) * k + 1).squareRoot()
            for j in 0..<(k - 1) { newHistory[c * (k - 1) + j] = window[j + 1] }
        }
        return (out, newHistory)
    }

    /// The elementwise end of the loop controller, given its two projections:
    /// `cur - tanh(forgetPre) * cur + tanh(gainPre) * message`.
    public static func loopCombine(
        cur: [Double], message: [Double], gainPre: [Double], forgetPre: [Double]
    ) -> [Double] {
        (0..<cur.count).map { cur[$0] - tanh(forgetPre[$0]) * cur[$0] + tanh(gainPre[$0]) * message[$0] }
    }

    /// One query token of attention. `q` is `heads x d` and `r` is `heads x
    /// dRel`, both already clipped (and times tau on the full-attention
    /// layers); `keys` and `values` are `t x kvHeads x d`, rows at positions
    /// `firstPos ..< firstPos + t`, K clipped and V normalized; `relTable` is
    /// `extent x dRel`, a row per distance; `sinks` is one logit per head.
    /// Query head `h` reads KV head `h / (heads / kvHeads)`. A key at distance
    /// `pos - keyPos` is masked when that is negative, or at least `window`
    /// when there is one; its score is `q . k / sqrt(d)` plus `r . relTable[t]`
    /// when `t < extent`. The softmax has one more logit, the sink, whose value
    /// is zero. Returns `heads x d`.
    public static func attentionStep(
        q: [Double], keys: [Double], values: [Double], firstPos: Int, pos: Int, r: [Double],
        relTable: [Double], sinks: [Double], window: Int?, extent: Int, kvHeads: Int
    ) -> [Double] {
        let heads = sinks.count
        let d = q.count / heads
        let dRel = r.count / heads
        let t = keys.count / (kvHeads * d)
        precondition(
            heads > 0 && heads % kvHeads == 0 && q.count == heads * d && keys.count == t * kvHeads * d
                && values.count == keys.count && r.count == heads * dRel && relTable.count == extent * dRel,
            "attentionStep shapes")
        let group = heads / kvHeads
        var out = [Double](repeating: 0, count: heads * d)
        for h in 0..<heads {
            let g = h / group
            var scores: [(j: Int, s: Double)] = []
            for j in 0..<t {
                let dist = pos - (firstPos + j)
                if dist < 0 || (window.map { dist >= $0 } ?? false) { continue }
                var s = 0.0
                for i in 0..<d { s += keys[(j * kvHeads + g) * d + i] * q[h * d + i] }
                s /= Double(d).squareRoot()
                if dist < extent {
                    for i in 0..<dRel { s += relTable[dist * dRel + i] * r[h * dRel + i] }
                }
                scores.append((j, s))
            }
            let top = max(scores.map { $0.s }.max() ?? -.infinity, sinks[h])
            var sum = exp(sinks[h] - top)
            for (j, s) in scores {
                let e = exp(s - top)
                sum += e
                for i in 0..<d { out[h * d + i] += e * values[(j * kvHeads + g) * d + i] }
            }
            for i in 0..<d { out[h * d + i] /= sum }
        }
        return out
    }

    /// The output gate: `attn * sigmoid(gatePre)`.
    public static func gate(_ attn: [Double], gatePre: [Double]) -> [Double] {
        zip(attn, gatePre).map { $0 / (1 + exp(-$1)) }
    }
}
