import Accelerate
import Emone
import Foundation

/// A DFlash block drafter (z-lab, `DFlashDraftModel`) run on the CPU in fp32,
/// for measuring how many tokens it would get accepted before any of it is
/// built on the GPU. Speed is not the point here; matching the reference is.
///
/// What it computes, from the reference `model.py`:
/// - context: the target's residual after `targetLayerIDs` at each committed
///   position, concatenated, through `fc` and `hidden_norm`. Every layer's
///   context K/V is its own `k_proj` / `v_proj` of that (no input norm), K
///   then `k_norm` and RoPE at the context position. Only context is cached.
/// - a block: `[last committed token, mask x (block-1)]` embedded by the
///   target, at positions `start ..< start + block`. Queries come from the
///   block; keys are context then block. Sliding layers are causal with a
///   window; full layers see the whole block.
/// - output: the final norm; the caller runs the target's LM head on it.
final class DFlashDrafterCPU {
    struct Config {
        let hidden: Int
        let layers: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let intermediate: Int
        let eps: Float
        let ropeTheta: Double
        let causal: [Bool]
        let window: [Int?]
        let targetLayerIDs: [Int]
        let maskTokenID: Int32
        let blockSize: Int
    }

    enum Failure: Error, CustomStringConvertible {
        case config(String)
        var description: String {
            switch self { case .config(let detail): "drafter config: \(detail)" }
        }
    }

    private struct Layer {
        let inputNorm: [Float]
        let postNorm: [Float]
        let q: [Float]
        let k: [Float]
        let v: [Float]
        let o: [Float]
        let qNorm: [Float]
        let kNorm: [Float]
        let gate: [Float]
        let up: [Float]
        let down: [Float]
        /// Context keys (normed, rotated) and values, row per position.
        var keys: [Float] = []
        var values: [Float] = []
    }

    let config: Config
    private var layers: [Layer]
    private let fc: [Float]
    private let hiddenNorm: [Float]
    private let finalNorm: [Float]
    private let invFreq: [Double]
    /// Committed context positions so far.
    private(set) var contextCount = 0

    static func readConfig(_ url: URL) throws -> Config {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Failure.config("not a JSON object")
        }
        let dflash = json["dflash_config"] as? [String: Any] ?? [:]
        func int(_ key: String) throws -> Int {
            if let value = dflash[key] as? Int ?? json[key] as? Int { return value }
            throw Failure.config("missing \(key)")
        }
        for unsupported in ["conv_kernel_size", "selector_rank"]
        where dflash[unsupported] != nil || json[unsupported] != nil {
            throw Failure.config("\(unsupported) is DFlash2, which this tool does not run")
        }
        if let scaling = json["rope_scaling"] as? [String: Any],
            let kind = scaling["rope_type"] as? String ?? scaling["type"] as? String,
            kind != "default"
        {
            throw Failure.config("rope_scaling \(kind) is not supported")
        }
        let ropeParameters = json["rope_parameters"] as? [String: Any]
        if let kind = ropeParameters?["rope_type"] as? String, kind != "default" {
            throw Failure.config("rope_parameters.rope_type \(kind) is not supported")
        }
        guard
            let theta = (json["rope_theta"] as? Double)
                ?? (ropeParameters?["rope_theta"] as? Double)
        else { throw Failure.config("missing rope_theta") }
        if let partial = json["partial_rotary_factor"] as? Double, partial != 1 {
            throw Failure.config("partial_rotary_factor \(partial) is not supported")
        }
        let hidden = try int("hidden_size")
        let layers = try int("num_hidden_layers")
        let heads = try int("num_attention_heads")
        let headDim = (json["head_dim"] as? Int) ?? hidden / heads
        let types =
            json["layer_types"] as? [String]
            ?? Array(repeating: "full_attention", count: layers)
        guard types.count == layers else { throw Failure.config("layer_types length") }
        let window = json["sliding_window"] as? Int
        let isCausal = json["is_causal"] as? Bool
        guard let ids = dflash["target_layer_ids"] as? [Int] ?? json["target_layer_ids"] as? [Int]
        else { throw Failure.config("missing target_layer_ids") }
        guard let mask = dflash["mask_token_id"] as? Int ?? json["mask_token_id"] as? Int else {
            throw Failure.config("missing mask_token_id")
        }
        return Config(
            hidden: hidden, layers: layers, heads: heads,
            kvHeads: try int("num_key_value_heads"), headDim: headDim,
            intermediate: try int("intermediate_size"),
            eps: Float((json["rms_norm_eps"] as? Double) ?? 1e-6),
            ropeTheta: theta,
            causal: types.map { isCausal ?? ($0 == "sliding_attention") },
            window: types.map { $0 == "sliding_attention" ? window : nil },
            targetLayerIDs: ids, maskTokenID: Int32(mask),
            blockSize: (dflash["block_size"] as? Int) ?? (json["block_size"] as? Int) ?? 16)
    }

    init(directory: URL) throws {
        let config = try Self.readConfig(directory.appendingPathComponent("config.json"))
        self.config = config
        let file = try SafeTensorsFile(url: directory.appendingPathComponent("model.safetensors"))
        let prefix = file.entries["model.fc.weight"] != nil ? "model." : ""
        func load(_ name: String, _ count: Int) throws -> [Float] {
            let values = try file.floats(prefix + name)
            guard values.count == count else {
                throw Failure.config("\(name) has \(values.count) values, expected \(count)")
            }
            return values
        }
        let h = config.hidden
        let qDim = config.heads * config.headDim
        let kvDim = config.kvHeads * config.headDim
        let f = config.intermediate
        fc = try load("fc.weight", h * h * config.targetLayerIDs.count)
        hiddenNorm = try load("hidden_norm.weight", h)
        finalNorm = try load("norm.weight", h)
        layers = try (0..<config.layers).map { l in
            let p = "layers.\(l)."
            return Layer(
                inputNorm: try load(p + "input_layernorm.weight", h),
                postNorm: try load(p + "post_attention_layernorm.weight", h),
                q: try load(p + "self_attn.q_proj.weight", qDim * h),
                k: try load(p + "self_attn.k_proj.weight", kvDim * h),
                v: try load(p + "self_attn.v_proj.weight", kvDim * h),
                o: try load(p + "self_attn.o_proj.weight", h * qDim),
                qNorm: try load(p + "self_attn.q_norm.weight", config.headDim),
                kNorm: try load(p + "self_attn.k_norm.weight", config.headDim),
                gate: try load(p + "mlp.gate_proj.weight", f * h),
                up: try load(p + "mlp.up_proj.weight", f * h),
                down: try load(p + "mlp.down_proj.weight", h * f))
        }
        let half = config.headDim / 2
        invFreq = (0..<half).map { 1.0 / pow(config.ropeTheta, Double(2 * $0) / Double(2 * half)) }
    }

    /// Clears the context cache.
    func reset() {
        for l in layers.indices {
            layers[l].keys.removeAll(keepingCapacity: true)
            layers[l].values.removeAll(keepingCapacity: true)
        }
        contextCount = 0
    }

    // MARK: - Math

    /// `y[rows, out] = x[rows, in] * w[out, in]^T`, as `(w * x^T)^T` so
    /// `vDSP_mmul` reads both operands row-major.
    static func linear(
        _ x: [Float], rows: Int, _ w: [Float], out: Int, in inner: Int
    ) -> [Float] {
        var xt = [Float](repeating: 0, count: rows * inner)
        vDSP_mtrans(x, 1, &xt, 1, vDSP_Length(inner), vDSP_Length(rows))
        var yt = [Float](repeating: 0, count: out * rows)
        vDSP_mmul(
            w, 1, xt, 1, &yt, 1, vDSP_Length(out), vDSP_Length(rows), vDSP_Length(inner))
        var y = [Float](repeating: 0, count: rows * out)
        vDSP_mtrans(yt, 1, &y, 1, vDSP_Length(rows), vDSP_Length(out))
        return y
    }

    /// RMSNorm of every `width`-wide group of `x` with `weight`.
    static func rmsNorm(_ x: [Float], width: Int, _ weight: [Float], eps: Float) -> [Float] {
        var y = x
        for start in stride(from: 0, to: x.count, by: width) {
            var sum: Float = 0
            for i in 0..<width { sum += x[start + i] * x[start + i] }
            let scale = 1 / (sum / Float(width) + eps).squareRoot()
            for i in 0..<width { y[start + i] = x[start + i] * scale * weight[i] }
        }
        return y
    }

    /// NeoX (rotate-half) RoPE over each head of one row, in place.
    private func rotate(_ x: inout [Float], row: Int, heads: Int, position: Int) {
        let d = config.headDim
        let half = d / 2
        let base = row * heads * d
        for i in 0..<half {
            let angle = Double(position) * invFreq[i]
            let c = Float(cos(angle))
            let s = Float(sin(angle))
            for h in 0..<heads {
                let a = base + h * d + i
                let x1 = x[a]
                let x2 = x[a + half]
                x[a] = x1 * c - x2 * s
                x[a + half] = x2 * c + x1 * s
            }
        }
    }

    // MARK: - Context

    /// Appends the target's features for the next `features.count` positions
    /// (each row the `targetLayerIDs` residuals concatenated, in order).
    func appendContext(_ features: [[Float]]) {
        guard !features.isEmpty else { return }
        let h = config.hidden
        let width = h * config.targetLayerIDs.count
        let rows = features.count
        var flat: [Float] = []
        flat.reserveCapacity(rows * width)
        for row in features {
            precondition(row.count == width, "feature width \(row.count), expected \(width)")
            flat += row
        }
        let projected = Self.rmsNorm(
            Self.linear(flat, rows: rows, fc, out: h, in: width), width: h, hiddenNorm,
            eps: config.eps)
        let kvDim = config.kvHeads * config.headDim
        for l in layers.indices {
            var k = Self.linear(projected, rows: rows, layers[l].k, out: kvDim, in: h)
            k = Self.rmsNorm(k, width: config.headDim, layers[l].kNorm, eps: config.eps)
            for r in 0..<rows {
                rotate(&k, row: r, heads: config.kvHeads, position: contextCount + r)
            }
            layers[l].keys += k
            layers[l].values += Self.linear(projected, rows: rows, layers[l].v, out: kvDim, in: h)
        }
        contextCount += rows
    }

    // MARK: - Block

    /// Runs one block whose embeddings are `embedded` (row 0 the last
    /// committed token, the rest the mask token) at positions starting at
    /// `contextCount`, and returns the final-normed rows 1..<block.
    func draft(_ embedded: [[Float]]) -> [[Float]] {
        let h = config.hidden
        let rows = embedded.count
        var hidden = embedded.flatMap { $0 }
        precondition(hidden.count == rows * h)
        for l in layers.indices {
            let normed = Self.rmsNorm(hidden, width: h, layers[l].inputNorm, eps: config.eps)
            let attended = attention(layer: l, normed: normed, rows: rows)
            for i in hidden.indices { hidden[i] += attended[i] }
            let post = Self.rmsNorm(hidden, width: h, layers[l].postNorm, eps: config.eps)
            let f = config.intermediate
            let gate = Self.linear(post, rows: rows, layers[l].gate, out: f, in: h)
            var up = Self.linear(post, rows: rows, layers[l].up, out: f, in: h)
            for i in up.indices { up[i] *= gate[i] / (1 + exp(-gate[i])) }
            let down = Self.linear(up, rows: rows, layers[l].down, out: h, in: f)
            for i in hidden.indices { hidden[i] += down[i] }
        }
        let out = Self.rmsNorm(hidden, width: h, finalNorm, eps: config.eps)
        return (1..<rows).map { Array(out[($0 * h)..<(($0 + 1) * h)]) }
    }

    /// Masks `scores` (key `i` sits at position `i`: context, then block) to
    /// what `queryPosition` may see in layer `l`, and softmaxes in place.
    private func softmaxVisible(
        _ scores: UnsafeMutableBufferPointer<Float>, layer l: Int, queryPosition: Int
    ) {
        var best = -Float.infinity
        for key in scores.indices {
            var visible = !(config.causal[l] && key > queryPosition)
            if let window = config.window[l] {
                if queryPosition - key >= window { visible = false }
                if !config.causal[l] && key - queryPosition >= window { visible = false }
            }
            if visible {
                best = max(best, scores[key])
            } else {
                scores[key] = -Float.infinity
            }
        }
        var sum: Float = 0
        for key in scores.indices {
            scores[key] = scores[key] == -Float.infinity ? 0 : exp(scores[key] - best)
            sum += scores[key]
        }
        for key in scores.indices { scores[key] /= sum }
    }

    private func attention(layer l: Int, normed: [Float], rows: Int) -> [Float] {
        let h = config.hidden
        let d = config.headDim
        let qDim = config.heads * d
        let kvDim = config.kvHeads * d
        let layer = layers[l]
        var q = Self.linear(normed, rows: rows, layer.q, out: qDim, in: h)
        q = Self.rmsNorm(q, width: d, layer.qNorm, eps: config.eps)
        var k = Self.linear(normed, rows: rows, layer.k, out: kvDim, in: h)
        k = Self.rmsNorm(k, width: d, layer.kNorm, eps: config.eps)
        let v = Self.linear(normed, rows: rows, layer.v, out: kvDim, in: h)
        for r in 0..<rows {
            rotate(&q, row: r, heads: config.heads, position: contextCount + r)
            rotate(&k, row: r, heads: config.kvHeads, position: contextCount + r)
        }
        let keys = layer.keys + k
        let values = layer.values + v
        let total = contextCount + rows
        let group = config.heads / config.kvHeads
        let scale = 1 / Float(d).squareRoot()
        var out = [Float](repeating: 0, count: rows * qDim)
        var scores = [Float](repeating: 0, count: total)
        keys.withUnsafeBufferPointer { kBuffer in
            values.withUnsafeBufferPointer { vBuffer in
                q.withUnsafeBufferPointer { qBuffer in
                    out.withUnsafeMutableBufferPointer { oBuffer in
                        scores.withUnsafeMutableBufferPointer { sBuffer in
                            guard let kp = kBuffer.baseAddress, let vp = vBuffer.baseAddress,
                                let qp = qBuffer.baseAddress, let op = oBuffer.baseAddress,
                                let sp = sBuffer.baseAddress
                            else { return }
                            for r in 0..<rows {
                                for head in 0..<config.heads {
                                    let kvHead = head / group
                                    let qBase = r * qDim + head * d
                                    // scores = K_head q: keys are rows of kvDim floats.
                                    for key in 0..<total {
                                        vDSP_dotpr(
                                            kp + key * kvDim + kvHead * d, 1, qp + qBase, 1,
                                            sp + key, vDSP_Length(d))
                                    }
                                    var s = scale
                                    vDSP_vsmul(sp, 1, &s, sp, 1, vDSP_Length(total))
                                    softmaxVisible(
                                        sBuffer, layer: l, queryPosition: contextCount + r)
                                    // out_head = sum over keys of weight * V_head row.
                                    for key in 0..<total where sp[key] != 0 {
                                        var w = sp[key]
                                        vDSP_vsma(
                                            vp + key * kvDim + kvHead * d, 1, &w,
                                            op + qBase, 1, op + qBase, 1, vDSP_Length(d))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return Self.linear(out, rows: rows, layer.o, out: h, in: qDim)
    }
}
