import Foundation

/// A DFlash block drafter's shape (z-lab `DFlashDraftModel`), read from its
/// `config.json`. Shared by the CPU reference drafter and the GPU one.
public struct DFlashDrafterConfig: Equatable, Sendable {
    public let hidden: Int
    public let layers: Int
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let intermediate: Int
    public let eps: Float
    public let ropeTheta: Double
    /// Per layer: whether a block row may see later rows.
    public let causal: [Bool]
    /// Per layer: the sliding window, nil for a full layer.
    public let window: [Int?]
    /// Target layers whose output residual (concatenated) is the context.
    public let targetLayerIDs: [Int]
    public let maskTokenID: Int32
    public let blockSize: Int

    public enum Failure: Error, CustomStringConvertible, Equatable {
        case config(String)
        public var description: String {
            switch self {
            case .config(let detail): "drafter config: \(detail)"
            }
        }
    }

    public static func read(_ url: URL) throws -> DFlashDrafterConfig {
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
            throw Failure.config("\(unsupported) is DFlash2, which this runtime does not run")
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
        return DFlashDrafterConfig(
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

    /// `[64 cosines, 64 sines]`-style RoPE rows for `count` positions from
    /// `start`: per row, `headDim / 2` cosines then as many sines, each angle
    /// `position / theta^(2i / headDim)` taken in double precision.
    public func ropeRows(start: Int, count: Int) -> [Float] {
        let half = headDim / 2
        var out = [Float](repeating: 0, count: count * headDim)
        for r in 0..<count {
            let position = Double(start + r)
            for i in 0..<half {
                let angle = position / pow(ropeTheta, Double(2 * i) / Double(headDim))
                out[r * headDim + i] = Float(cos(angle))
                out[r * headDim + half + i] = Float(sin(angle))
            }
        }
        return out
    }
}
