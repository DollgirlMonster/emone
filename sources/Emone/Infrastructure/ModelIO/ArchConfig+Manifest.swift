import Foundation

/// Resolving a model's architecture: the family's preset, or the manifest's own
/// declaration when the family has no preset.
///
/// `ArchConfig.knownArchitectures` holds one preset per family, which works
/// while a family has a single geometry. The dense Qwen 3.5 family does not:
/// the 2B and 4B are hidden 2048 with a 6144-wide FFN and the 9B is 12288, all
/// under one `ModelFamily` case. Rather than split the enum or carry three
/// presets, the architecture comes from the manifest, which already declares
/// every field the presets spell -- geometry, the full-attention layer mask,
/// the Gated-DeltaNet widths, and the layer conventions.
///
/// The conventions are *required*, not defaulted. The presets state them per
/// family and the kernels depend on them structurally: reading a gated
/// attention output as ungated, or a NeoX sub-dimension RoPE as the interleaved
/// one, yields fluent nonsense rather than a shape error, so a manifest that
/// omits one is refused by name instead of being run under an assumption.
public enum ArchResolutionError: Error, CustomStringConvertible {
    case unsupportedFamily(String)
    case manifestOmitsField(family: String, field: String)
    case unsupportedGeometry(family: String, hiddenSize: Int, numLayers: Int)

    public var description: String {
        switch self {
        case .unsupportedFamily(let family):
            return "model declares family \(family), which this runtime does not implement"
        case .unsupportedGeometry(let family, let hidden, let layers):
            return "model declares family \(family) at hidden size \(hidden) and "
                + "\(layers) layers; this runtime knows that family only as "
                + "Qwen3.8-Flash-Next 125B-A6B (2560 x 48) and Qwen4-35B-A3B (2048 x 40)"
        case .manifestOmitsField(let family, let field):
            return "the \(family) manifest does not declare \(field); this family's "
                + "architecture is read from the manifest, and that field cannot be "
                + "assumed without risking a silently wrong model"
        }
    }
}

extension ArchConfig {

    /// A model's native context from its manifest alone, without loading any
    /// weights, so a server can state each catalog model's limit before it
    /// loads. Nil when the manifest cannot be read; the load reports that
    /// better than a guess here could.
    public static func nativeContextTokens(directoryURL: URL) -> Int? {
        guard let family = try? ManifestReader.peekFamily(directoryURL: directoryURL),
            let arch = try? resolved(forFamily: family, directoryURL: directoryURL)
        else { return nil }
        return arch.nativeContextTokens
    }

    /// The architecture to load a model at: its family's preset when there is
    /// one, otherwise the manifest's own declaration.
    public static func resolved(
        forFamily family: ModelFamily,
        directoryURL: URL
    ) throws -> ArchConfig {
        if family == .qwen38flash {
            let manifest = try ManifestReader.read(directoryURL: directoryURL)
            return try qwen4ExpVariant(matching: manifest.arch)
        }
        if let preset = knownArchitectures[family] { return preset }
        // Only the dense family is known to be readable this way. Anything else
        // keeps the previous behaviour: refused by name.
        guard family == .qwen35Dense else {
            throw ArchResolutionError.unsupportedFamily(family.rawValue)
        }
        // `read`, not `load`: this is precisely the case `load` cannot serve --
        // there is no GPU config to validate the manifest against yet.
        let manifest = try ManifestReader.read(directoryURL: directoryURL)
        return try from(manifest: manifest.arch, family: family)
    }

    /// The `.qwen38flash` preset whose geometry the manifest declares.
    ///
    /// A preset, not the manifest's own fields: the extension geometry is
    /// optional in a manifest (older installs omit it), so the preset is
    /// matched on hidden size and depth and then validated field by field
    /// against the manifest at load -- extension fields included whenever the
    /// manifest declares them -- as for every other family.
    static func qwen4ExpVariant(matching arch: ManifestArch) throws -> ArchConfig {
        guard
            let variant = qwen4ExpVariants.first(where: {
                $0.hiddenSize == arch.hiddenSize && $0.numLayers == arch.numLayers
            })
        else {
            throw ArchResolutionError.unsupportedGeometry(
                family: ModelFamily.qwen38flash.rawValue,
                hiddenSize: arch.hiddenSize,
                numLayers: arch.numLayers)
        }
        return variant
    }

    /// The architecture a manifest declares.
    static func from(manifest arch: ManifestArch, family: ModelFamily) throws -> ArchConfig {
        func required<T>(_ value: T?, _ field: String) throws -> T {
            guard let value else {
                throw ArchResolutionError.manifestOmitsField(
                    family: family.rawValue,
                    field: field)
            }
            return value
        }
        // The Gated-DeltaNet geometry, on the same terms: the CPU engine reads
        // it from the snapshot config and the GPU path must read it from the
        // manifest rather than from a preset that describes another model.
        let linear = LinearAttentionConfig(
            numKHeads: try required(arch.linearNumKHeads, "linearNumKHeads"),
            numVHeads: try required(arch.linearNumVHeads, "linearNumVHeads"),
            keyHeadDim: try required(arch.linearKeyHeadDim, "linearKeyHeadDim"),
            valueHeadDim: try required(arch.linearValueHeadDim, "linearValueHeadDim"),
            convKernelSize: try required(arch.linearConvKernelSize, "linearConvKernelSize"),
            // Qwen 3.5 and 3.6 are the same lineage; Qwen3.8 is the family that
            // states `sigmoid`. Declared here rather than defaulted from the
            // other one, which is the point the config type makes.
            outputGate: .silu)
        return ArchConfig(
            hiddenSize: arch.hiddenSize,
            intermediateSize: arch.ffnIntermediate,
            moeIntermediateSize: arch.moeIntermediateSize,
            numHeads: arch.numHeads,
            numKVHeads: arch.numKVHeads,
            numFullKVHeads: arch.numFullKVHeads,
            headDim: arch.headDim,
            fullHeadDim: arch.fullHeadDim,
            vocabSize: arch.vocabSize,
            slidingWindow: arch.slidingWindow,
            finalLogitSoftcap: arch.finalLogitSoftcap,
            ropeTheta: arch.ropeTheta,
            fullRopeTheta: arch.fullRopeTheta,
            partialRotaryFactor: arch.partialRotaryFactor,
            numLayers: arch.numLayers,
            numExperts: arch.numExperts,
            topKExperts: arch.topKExperts,
            tieWordEmbeddings: arch.tieWordEmbeddings,
            attentionKEqV: arch.attentionKEqV,
            fullAttentionLayerMask: arch.fullAttentionLayerMask.map { UInt8($0) },
            hiddenActivation: arch.hiddenActivation,
            family: family,
            attnOutputGate: try required(arch.attnOutputGate, "attnOutputGate"),
            attentionScale: try required(arch.attentionScale, "attentionScale"),
            embeddingScaledBySqrtHidden: try required(
                arch.embeddingScaledBySqrtHidden,
                "embeddingScaledBySqrtHidden"),
            routerScaled: try required(arch.routerScaled, "routerScaled"),
            ffnSandwichNorms: try required(arch.ffnSandwichNorms, "ffnSandwichNorms"),
            sharedExpertGated: try required(arch.sharedExpertGated, "sharedExpertGated"),
            ropeNeoxSubdim: try required(arch.ropeNeoxSubdim, "ropeNeoxSubdim"),
            linearAttention: linear,
            routerNormTopK: arch.routerNormTopK ?? false,
            quantGroupSize: arch.quantGroupSize ?? 64)
    }
}
