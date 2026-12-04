import Foundation

/// CPU reference for Inkling 2's routed experts: the NVFP4 and MXFP8 formats
/// the checkpoint stores them in, the `situ` activation, sigmoid routing and
/// the routed MoE for one token.
///
/// This mirrors `benchmark/inkling2_ref.py`, which is the ground truth; the
/// fixtures under `tests/Emone/Kernels/Inkling2/Inkling2Fixtures` are written
/// from it, and `Inkling2RefTests` holds this file to them. The Metal kernels
/// are then tested against this reference. Decoding and every reduction run in
/// `Double`, so the only rounding is the format's own and the final `Float`.
///
/// Layouts are the checkpoint's, per expert:
/// - NVFP4: `packed` is `[rows, cols/2]` bytes, low nibble the even column;
///   `scales` is E4M3FN `[rows, cols/16]`, finite and nonnegative; the value is
///   `E2M1 * E4M3(scale) * amax / denominator`.
/// - MXFP8: `codes` is E4M3FN `[rows, cols]`; `scales` is UE8M0
///   `[rows, cols/32]`; the value is `E4M3 * 2^(scale - 127)`.
/// - `w13` interleaves gate and up by row: row `2i` is gate row `i`, row
///   `2i+1` is up row `i`.
public enum Inkling2Ref {
    public static let nvfp4Block = 16
    public static let mxfp8Block = 32
    public static let routeNormEps = 1e-20

    public enum FormatError: Error, Equatable {
        case shape(String)
        case badScale(String)
        case nanCode(String)
    }

    // MARK: - Code points

    public static let e2m1: [Double] = [
        0, 0.5, 1, 1.5, 2, 3, 4, 6,
        -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
    ]

    /// E4M3FN: bias 7, no infinities, 0x7F and 0xFF are NaN.
    public static func e4m3fn(_ code: UInt8) -> Double {
        let magnitude = code & 0x7F
        if magnitude == 0x7F { return .nan }
        let exponent = Int(magnitude >> 3)
        let mantissa = Double(magnitude & 0x07)
        let value =
            exponent == 0
            ? mantissa * 0x1p-9
            : (1.0 + mantissa / 8.0) * Double(sign: .plus, exponent: exponent - 7, significand: 1)
        return code & 0x80 != 0 ? -value : value
    }

    /// UE8M0: a bare power of two, 255 is NaN.
    public static func ue8m0(_ code: UInt8) -> Double {
        code == 0xFF ? .nan : Double(sign: .plus, exponent: Int(code) - 127, significand: 1)
    }

    // MARK: - Dequant

    public static func nvfp4OuterScale(amax: Float, denominator: Float) throws -> Double {
        guard amax.isFinite, amax >= 0 else { throw FormatError.badScale("amax \(amax)") }
        guard denominator.isFinite, denominator > 0 else {
            throw FormatError.badScale("denominator \(denominator)")
        }
        return Double(amax) / Double(denominator)
    }

    /// One NVFP4 matrix to row-major `Double` `[rows, cols]`.
    public static func dequantNVFP4(
        packed: [UInt8], scales: [UInt8], rows: Int, cols: Int, outerScale: Double
    ) throws -> [Double] {
        guard cols % nvfp4Block == 0 else { throw FormatError.shape("cols \(cols) % 16") }
        guard packed.count == rows * cols / 2, scales.count == rows * cols / nvfp4Block else {
            throw FormatError.shape("packed \(packed.count), scales \(scales.count) for [\(rows), \(cols)]")
        }
        if let bad = scales.first(where: { $0 & 0x80 != 0 || $0 == 0x7F }) {
            throw FormatError.badScale("NVFP4 block scale 0x\(String(bad, radix: 16))")
        }
        var out = [Double](repeating: 0, count: rows * cols)
        for i in 0..<(rows * cols) {
            let byte = packed[i / 2]
            let code = i % 2 == 0 ? byte & 0x0F : byte >> 4
            let block = e4m3fn(scales[i / nvfp4Block])
            out[i] = e2m1[Int(code)] * block * outerScale
        }
        return out
    }

    /// One MXFP8 matrix to row-major `Double` `[rows, cols]`.
    public static func dequantMXFP8(
        codes: [UInt8], scales: [UInt8], rows: Int, cols: Int
    ) throws -> [Double] {
        guard cols % mxfp8Block == 0 else { throw FormatError.shape("cols \(cols) % 32") }
        guard codes.count == rows * cols, scales.count == rows * cols / mxfp8Block else {
            throw FormatError.shape("codes \(codes.count), scales \(scales.count) for [\(rows), \(cols)]")
        }
        if scales.contains(0xFF) { throw FormatError.badScale("UE8M0 255 is NaN") }
        var out = [Double](repeating: 0, count: rows * cols)
        for i in 0..<(rows * cols) {
            let value = e4m3fn(codes[i])
            if value.isNaN { throw FormatError.nanCode("E4M3FN NaN at \(i)") }
            out[i] = value * ue8m0(scales[i / mxfp8Block])
        }
        return out
    }

    /// Row-interleaved `w13` `[2*nFF, cols]` to (gate, up), each `[nFF, cols]`.
    public static func splitW13(_ w13: [Double], cols: Int) -> (gate: [Double], up: [Double]) {
        let rows = w13.count / cols
        precondition(rows % 2 == 0 && rows * cols == w13.count, "w13 needs an even row count")
        var gate: [Double] = []
        var up: [Double] = []
        gate.reserveCapacity(w13.count / 2)
        up.reserveCapacity(w13.count / 2)
        for row in 0..<rows {
            let slice = w13[(row * cols)..<((row + 1) * cols)]
            if row % 2 == 0 { gate.append(contentsOf: slice) } else { up.append(contentsOf: slice) }
        }
        return (gate, up)
    }

    // MARK: - GEMV, situ, routing, MoE

    /// `y[m] = sum_n W[m, n] x[n]`, accumulated in `Double`.
    public static func gemv(_ w: [Double], rows: Int, cols: Int, x: [Double]) -> [Double] {
        precondition(w.count == rows * cols && x.count == cols, "gemv shape")
        return (0..<rows).map { row in
            var acc = 0.0
            for col in 0..<cols { acc += w[row * cols + col] * x[col] }
            return acc
        }
    }

    public static func situ(gate: Double, up: Double, beta: Double, linearBeta: Double) -> Double {
        let act = beta * tanh(gate / beta) * (1.0 / (1.0 + exp(-gate)))
        return act * (linearBeta > 0 ? linearBeta * tanh(up / linearBeta) : up)
    }

    /// Experts are chosen on `sigmoid(logits) + bias`; the weights use the
    /// unbiased sigmoid, normalized over the chosen experts, then scaled. Ties
    /// go to the lower expert id.
    public static func route(
        logits: [Double], bias: [Double]?, topK: Int, routeScale: Double
    ) -> (ids: [Int], weights: [Double]) {
        let probs = logits.map { 1.0 / (1.0 + exp(-$0)) }
        let selection = bias.map { b in zip(probs, b).map { $0 + $1 } } ?? probs
        let ids = selection.indices
            .sorted { selection[$0] != selection[$1] ? selection[$0] > selection[$1] : $0 < $1 }
            .prefix(topK)
        let chosen = ids.map { probs[$0] }
        let sum = chosen.reduce(0, +) + routeNormEps
        return (Array(ids), chosen.map { $0 / sum * routeScale })
    }

    public struct Expert: Sendable {
        public var gate: [Double]  // [nFF, hidden]
        public var up: [Double]  // [nFF, hidden]
        public var down: [Double]  // [hidden, nFF]
        public init(gate: [Double], up: [Double], down: [Double]) {
            self.gate = gate
            self.up = up
            self.down = down
        }
    }

    public struct MoEResult: Sendable {
        public var logits: [Double]
        public var ids: [Int]
        public var weights: [Double]
        /// Per chosen expert, best first: the situ activation `[nFF]`.
        public var h: [[Double]]
        /// Per chosen expert, best first: the down output `[hidden]`.
        public var expertOut: [[Double]]
        public var y: [Double]
    }

    public struct MoEConfig: Sendable {
        public var hidden: Int
        public var nFF: Int
        public var topK: Int
        public var routeScale: Double
        public var situBeta: Double
        public var situLinearBeta: Double
        public init(
            hidden: Int, nFF: Int, topK: Int, routeScale: Double,
            situBeta: Double, situLinearBeta: Double
        ) {
            self.hidden = hidden
            self.nFF = nFF
            self.topK = topK
            self.routeScale = routeScale
            self.situBeta = situBeta
            self.situLinearBeta = situLinearBeta
        }
    }

    /// The routed MoE for one token, with every intermediate.
    public static func moe(
        x: [Double], routerW: [Double], routerBias: [Double]?,
        experts: [Expert], config c: MoEConfig
    ) -> MoEResult {
        let logits = gemv(routerW, rows: experts.count, cols: c.hidden, x: x)
        let (ids, weights) = route(
            logits: logits, bias: routerBias, topK: c.topK, routeScale: c.routeScale)
        var hs: [[Double]] = []
        var outs: [[Double]] = []
        var y = [Double](repeating: 0, count: c.hidden)
        for (e, w) in zip(ids, weights) {
            let expert = experts[e]
            let g = gemv(expert.gate, rows: c.nFF, cols: c.hidden, x: x)
            let u = gemv(expert.up, rows: c.nFF, cols: c.hidden, x: x)
            let h = zip(g, u).map {
                situ(gate: $0, up: $1, beta: c.situBeta, linearBeta: c.situLinearBeta)
            }
            let out = gemv(expert.down, rows: c.hidden, cols: c.nFF, x: h)
            for i in 0..<c.hidden { y[i] += w * out[i] }
            hs.append(h)
            outs.append(out)
        }
        return MoEResult(
            logits: logits, ids: ids, weights: weights, h: hs, expertOut: outs, y: y)
    }
}
