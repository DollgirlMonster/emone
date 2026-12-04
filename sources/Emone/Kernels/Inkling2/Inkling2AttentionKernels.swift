import Metal

/// One query token of Inkling 2 attention (decode), from
/// `Metal/Inkling2/inkling2_attention.metal`: grouped-query attention with no
/// RoPE, the learned relative-position bias, the per-head sink, an optional
/// sliding window and an optional sigmoid output gate.
///
/// Compiled as its own library (`MetalContext.moduleLibrary`, module
/// "inkling2_attention"), so a compile error here throws from this `init` and
/// stops nothing else.
///
/// The head dimension is fixed at 128, the model's. The KV layout here is a
/// plain `[rows, kvHeads, 128]` half array whose row 0 sits at `firstPos`;
/// the cache the runtime will keep is not written yet, so this is the layout
/// to fit, not one already in use. Tested against `Inkling2LayerRef` in
/// `Inkling2AttentionKernelTests`. First cut, for correctness; not tuned.
final class Inkling2AttentionKernels {
    static let headDim = 128
    /// The relative query takes one lane of a simdgroup per dimension.
    static let maxRelDim = 32
    private static let threads = 256

    private let decodePipeline: MTLComputePipelineState

    init(context: MetalContext) throws {
        let library = try MetalContext.moduleLibrary(device: context.device, module: "inkling2_attention")
        let name = "inkling2_attention_decode"
        guard let function = library.makeFunction(name: name) else {
            throw MetalError.missingFunction(name)
        }
        decodePipeline = try context.device.makeComputePipelineState(function: function)
        if decodePipeline.maxTotalThreadsPerThreadgroup < Self.threads {
            let most = decodePipeline.maxTotalThreadsPerThreadgroup
            throw MetalError.libraryCompileFailed(
                "inkling2_attention: the pipeline allows only \(most) threads, needs \(Self.threads)")
        }
    }

    /// The shape of one decode step. `window` nil means every earlier key.
    struct Shape {
        var heads: Int
        var kvHeads: Int
        var relDim: Int
        var extent: Int
        var keys: Int
        var firstPos: Int
        var pos: Int
        var window: Int?
    }

    /// `q` half `[heads, 128]` and `r` half `[heads, relDim]`, both already
    /// clipped (and times tau on the full-attention layers); `keys` and
    /// `values` half `[shape.keys, kvHeads, 128]`; `relTable` float `[extent,
    /// relDim]`, a row per distance; `sinks` half `[heads]`; `gatePre` half
    /// `[heads, 128]` or nil for no gate; `out` half `[heads, 128]`.
    func encodeDecode(
        commandBuffer: MTLCommandBuffer, q: MTLBuffer, keys: MTLBuffer, values: MTLBuffer,
        r: MTLBuffer, relTable: MTLBuffer, sinks: MTLBuffer, gatePre: MTLBuffer?, out: MTLBuffer,
        shape s: Shape
    ) throws {
        precondition(
            s.heads > 0 && s.kvHeads > 0 && s.heads % s.kvHeads == 0,
            "attention heads \(s.heads) must be a multiple of kv heads \(s.kvHeads)")
        precondition(
            s.relDim > 0 && s.relDim <= Self.maxRelDim && s.extent > 0,
            "attention relDim 1...\(Self.maxRelDim) and extent > 0, got \(s.relDim), \(s.extent)")
        precondition(s.keys > 0 && s.firstPos >= 0 && s.pos >= 0, "attention keys and positions")
        precondition(s.window.map { $0 > 0 } ?? true, "attention window must be positive")
        precondition(
            s.firstPos + s.keys <= Int(Int32.max) && s.pos <= Int(Int32.max), "attention positions past Int32")
        let rowBytes = s.kvHeads * Self.headDim * 2
        precondition(
            keys.length >= s.keys * rowBytes && values.length >= s.keys * rowBytes
                && relTable.length >= s.extent * s.relDim * 4,
            "attention: keys, values or relTable shorter than the shape")
        precondition(out !== q && out !== values, "attention cannot write over its inputs")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(decodePipeline)
        for (i, buffer) in [q, keys, values, r, relTable, sinks, gatePre ?? q, out].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: i)
        }
        // Inkling2AttentionParams, nine uints in order.
        var params: [UInt32] = [
            s.keys, s.firstPos, s.pos, s.window ?? 0, s.extent, s.heads, s.kvHeads, s.relDim,
            gatePre == nil ? 0 : 1,
        ].map { UInt32($0) }
        encoder.setBytes(&params, length: params.count * 4, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: s.heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threads, height: 1, depth: 1))
        encoder.releaseEncoder()
    }
}
