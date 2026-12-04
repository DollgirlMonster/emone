import Metal

/// Metal kernels for the Inkling 2 layer operations emone has no kernel for
/// yet, from `Metal/Inkling2/inkling2_layer.metal`, one token at a time: the
/// short convolution with its state, the L2 clip on Q, K and the relative
/// query, the depth mix ("block attention residuals"), and the elementwise end
/// of the loop controller (its two projections are plain BF16 GEMVs).
///
/// Compiled as its own library (`MetalContext.moduleLibrary`, module
/// "inkling2_layer"), apart from the expert kernels, so a compile error here
/// throws from this `init` and stops nothing else. Nothing here reads the
/// router's or the experts' buffers.
///
/// Sizes and thresholds are parameters: the real config was not readable when
/// this was written. Tested against `Inkling2LayerRef` in
/// `Inkling2LayerKernelTests`. First cut, for correctness; not tuned.
final class Inkling2LayerKernels {
    private static let rowsPerThreadgroup = 8

    /// The depth-mix kernel keeps one score per state in registers.
    static let mixMaxStates = 16
    private static let mixThreads = 256

    private let convPipeline: MTLComputePipelineState
    private let clipPipeline: MTLComputePipelineState
    private let mixPipeline: MTLComputePipelineState
    private let combinePipeline: MTLComputePipelineState

    init(context: MetalContext) throws {
        let library = try MetalContext.moduleLibrary(device: context.device, module: "inkling2_layer")
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        convPipeline = try make("inkling2_short_conv")
        clipPipeline = try make("inkling2_l2_clip")
        mixPipeline = try make("inkling2_depth_mix")
        combinePipeline = try make("inkling2_loop_combine")
        // The clip and the mix are written for 256-thread threadgroups.
        for pipeline in [clipPipeline, mixPipeline] where pipeline.maxTotalThreadsPerThreadgroup < Self.mixThreads {
            throw MetalError.libraryCompileFailed(
                "inkling2_layer: a pipeline allows only \(pipeline.maxTotalThreadsPerThreadgroup) threads, needs \(Self.mixThreads)")
        }
    }

    private static func elementwise(_ count: Int, _ pipeline: MTLComputePipelineState) -> (MTLSize, MTLSize) {
        let width = min(256, pipeline.maxTotalThreadsPerThreadgroup)
        return (
            MTLSize(width: (count + width - 1) / width, height: 1, depth: 1),
            MTLSize(width: width, height: 1, depth: 1))
    }

    /// One token of the short convolution over `channels` channels of width
    /// `k`, with the residual and the `1/sqrt((taps ? 2 : 1) * k + 1)` scale.
    /// `x` and `out` are half `[channels]`; `state` is float `[channels,
    /// k-1]`, oldest first, and moves on by one in place; `weight` is
    /// bfloat16 `[channels, k]`, tap 0 the oldest input; `taps` is half
    /// `[heads, k]`, lag 0 the newest input, or nil (then `heads` is ignored).
    func encodeShortConv(
        commandBuffer: MTLCommandBuffer, x: MTLBuffer, state: MTLBuffer, weight: MTLBuffer,
        taps: MTLBuffer?, out: MTLBuffer, channels: Int, k: Int, heads: Int = 0
    ) throws {
        precondition(channels > 0 && k >= 2, "short conv needs channels > 0 and k >= 2, got \(channels), \(k)")
        let h = taps == nil ? 0 : heads
        precondition(
            taps == nil || (h > 0 && channels % h == 0),
            "short conv taps need heads > 0 dividing \(channels), got \(heads)")
        precondition(out !== x, "short conv cannot write over its input")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(convPipeline)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(state, offset: 0, index: 1)
        encoder.setBuffer(weight, offset: 0, index: 2)
        // Unread when H is 0, but the slot still needs a buffer.
        encoder.setBuffer(taps ?? x, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        var c = UInt32(channels)
        var kValue = UInt32(k)
        var hValue = UInt32(h)
        encoder.setBytes(&c, length: 4, index: 5)
        encoder.setBytes(&kValue, length: 4, index: 6)
        encoder.setBytes(&hValue, length: 4, index: 7)
        let (groups, threads) = Self.elementwise(channels, convPipeline)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        encoder.releaseEncoder()
    }

    /// Each of `rows` rows of `dim` (half), times `scale` (bfloat16, the same
    /// shape) if given, to an L2 norm of at most `threshold`, then times
    /// `mult` (the log-scaled position on the full-attention layers, else 1).
    /// `out` may be `x`.
    func encodeL2Clip(
        commandBuffer: MTLCommandBuffer, x: MTLBuffer, scale: MTLBuffer?, out: MTLBuffer,
        rows: Int, dim: Int, threshold: Float, mult: Float = 1
    ) throws {
        precondition(rows > 0 && dim > 0, "clip shape [\(rows), \(dim)]")
        precondition(threshold.isFinite && threshold > 0, "clip threshold must be finite and positive")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(clipPipeline)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(scale ?? x, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        var r = UInt32(rows)
        var d = UInt32(dim)
        var t = threshold
        var m = mult
        var hasScale: UInt32 = scale == nil ? 0 : 1
        encoder.setBytes(&r, length: 4, index: 3)
        encoder.setBytes(&d, length: 4, index: 4)
        encoder.setBytes(&t, length: 4, index: 5)
        encoder.setBytes(&m, length: 4, index: 6)
        encoder.setBytes(&hasScale, length: 4, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// The depth mix for one token: `states` half `[states, dim]` (the earlier
    /// block outputs and the current stream, raw, contiguous), `queries`
    /// float `[queries, dim]`, `out` half `[queries, dim]`.
    func encodeDepthMix(
        commandBuffer: MTLCommandBuffer, states: MTLBuffer, queries: MTLBuffer, out: MTLBuffer,
        stateCount: Int, queryCount: Int, dim: Int
    ) throws {
        precondition(
            stateCount > 0 && stateCount <= Self.mixMaxStates,
            "depth mix takes 1...\(Self.mixMaxStates) states, got \(stateCount)")
        precondition(queryCount > 0 && dim > 0, "depth mix shape \(queryCount) x \(dim)")
        precondition(out !== states, "depth mix cannot write over its states")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(mixPipeline)
        encoder.setBuffer(states, offset: 0, index: 0)
        encoder.setBuffer(queries, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        var s = UInt32(stateCount)
        var d = UInt32(dim)
        encoder.setBytes(&s, length: 4, index: 3)
        encoder.setBytes(&d, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: queryCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.mixThreads, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// `out = cur - tanh(forgetPre) * cur + tanh(gainPre) * message`, all half
    /// `[count]`. `out` may be `cur`.
    func encodeLoopCombine(
        commandBuffer: MTLCommandBuffer, cur: MTLBuffer, message: MTLBuffer,
        gainPre: MTLBuffer, forgetPre: MTLBuffer, out: MTLBuffer, count: Int
    ) throws {
        precondition(count > 0, "loop combine needs count > 0")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(combinePipeline)
        encoder.setBuffer(cur, offset: 0, index: 0)
        encoder.setBuffer(message, offset: 0, index: 1)
        encoder.setBuffer(gainPre, offset: 0, index: 2)
        encoder.setBuffer(forgetPre, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        var n = UInt32(count)
        encoder.setBytes(&n, length: 4, index: 5)
        let (groups, threads) = Self.elementwise(count, combinePipeline)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        encoder.releaseEncoder()
    }
}
