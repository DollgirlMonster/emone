import Metal

/// The two formats Inkling 2's checkpoint stores routed experts in.
enum Inkling2ExpertFormat: String, Sendable, CaseIterable {
    /// E2M1 with an E4M3 scale per 16 columns and a per-expert outer scale.
    case nvfp4
    /// E4M3 with a UE8M0 scale per 32 columns.
    case mxfp8

    /// Columns per scale byte.
    var block: Int { self == .nvfp4 ? 16 : 32 }

    /// Weight bytes in one row of `cols` columns.
    func rowBytes(cols: Int) -> Int { self == .nvfp4 ? cols / 2 : cols }

    /// Scale bytes in one row of `cols` columns.
    func scaleBytes(cols: Int) -> Int { cols / block }

    /// The weight-row alignment the kernel's vector loads need, in bytes.
    var rowAlignment: Int { self == .nvfp4 ? 8 : 16 }
}

/// Metal kernels for Inkling 2's routed experts in NVFP4 and MXFP8, from
/// `Metal/Inkling2/inkling2.metal`: a plain GEMV, the router (logits, then a
/// sigmoid top-k with the selection bias), the per-expert gate-up with `situ`,
/// and the down projection fused with the routing-weighted combine.
///
/// The router writes `ids` (`uint32[topK]`) and `weights` (`float[topK]`),
/// best first; the expert kernels read exactly those two buffers. That pair is
/// the only contract between the router and the experts.
///
/// The library compiles on its own (`MetalContext.moduleLibrary`), so a
/// compile error here throws from this `init` and nowhere else.
///
/// Tested against `Inkling2Ref` in `Inkling2ExpertKernelTests`. First cut for
/// correctness, one simdgroup per output row; not tuned or benchmarked yet.
final class Inkling2ExpertKernels {
    private static let rowsPerThreadgroup = 8

    private let gemvPipelines: [Inkling2ExpertFormat: MTLComputePipelineState]
    private let gateUpPipelines: [Inkling2ExpertFormat: MTLComputePipelineState]
    private let downPipelines: [Inkling2ExpertFormat: MTLComputePipelineState]
    private let routerLogitsPipeline: MTLComputePipelineState
    private let routerSelectPipeline: MTLComputePipelineState

    /// The select kernel keeps `experts / 32` scores per lane in registers.
    static let routerMaxExperts = 1024
    /// And chooses at most one expert per lane of a simdgroup per round.
    static let routerMaxTopK = 32

    init(context: MetalContext) throws {
        let library = try MetalContext.moduleLibrary(device: context.device, module: "inkling2")
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        var gemv: [Inkling2ExpertFormat: MTLComputePipelineState] = [:]
        var gateUp: [Inkling2ExpertFormat: MTLComputePipelineState] = [:]
        var down: [Inkling2ExpertFormat: MTLComputePipelineState] = [:]
        for format in Inkling2ExpertFormat.allCases {
            gemv[format] = try make("inkling2_gemv_\(format.rawValue)")
            gateUp[format] = try make("inkling2_gate_up_situ_\(format.rawValue)")
            down[format] = try make("inkling2_down_combine_\(format.rawValue)")
        }
        self.gemvPipelines = gemv
        self.gateUpPipelines = gateUp
        self.downPipelines = down
        self.routerLogitsPipeline = try make("inkling2_router_logits")
        self.routerSelectPipeline = try make("inkling2_router_select")
    }

    private static func threadgroups(rows: Int, height: Int = 1) -> MTLSize {
        MTLSize(
            width: (rows + rowsPerThreadgroup - 1) / rowsPerThreadgroup,
            height: height, depth: 1)
    }

    private static let threadsPerThreadgroup = MTLSize(
        width: 32 * rowsPerThreadgroup, height: 1, depth: 1)

    private static func checkShape(_ format: Inkling2ExpertFormat, cols: Int, offset: Int) {
        precondition(
            cols > 0 && cols % format.block == 0,
            "\(format) needs cols % \(format.block) == 0, got \(cols)")
        precondition(
            offset % format.rowAlignment == 0,
            "\(format) weights need a \(format.rowAlignment)-aligned offset, got \(offset)")
    }

    /// `y[m] = outer * W[m, :] . x` for one `[m, n]` matrix. `x` and `y` are
    /// half; `outer` is the NVFP4 `amax / denominator` (pass 1 for MXFP8).
    func encodeGEMV(
        commandBuffer: MTLCommandBuffer, format: Inkling2ExpertFormat,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        x: MTLBuffer, xOffset: Int = 0,
        y: MTLBuffer, yOffset: Int = 0,
        m: Int, n: Int, outer: Float = 1
    ) throws {
        Self.checkShape(format, cols: n, offset: weightsOffset)
        precondition(xOffset % 8 == 0, "x is read as half4, so its offset must be 8-aligned")
        guard let encoder = commandBuffer.timedComputeEncoder(),
            let pipeline = gemvPipelines[format]
        else { throw MetalError.commandEncoderFailed }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(y, offset: yOffset, index: 3)
        var mValue = UInt32(m)
        var nValue = UInt32(n)
        var outerValue = outer
        encoder.setBytes(&mValue, length: 4, index: 4)
        encoder.setBytes(&nValue, length: 4, index: 5)
        encoder.setBytes(&outerValue, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            Self.threadgroups(rows: m), threadsPerThreadgroup: Self.threadsPerThreadgroup)
        encoder.releaseEncoder()
    }

    /// `logits[e] = W[e, :] . x` for the router: `W` bfloat16 `[experts,
    /// hidden]`, `x` half, `logits` float `[experts]`.
    func encodeRouterLogits(
        commandBuffer: MTLCommandBuffer, router: MTLBuffer, x: MTLBuffer,
        logits: MTLBuffer, experts: Int, hidden: Int
    ) throws {
        precondition(experts > 0 && hidden > 0, "router shape [\(experts), \(hidden)]")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(routerLogitsPipeline)
        encoder.setBuffer(router, offset: 0, index: 0)
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(logits, offset: 0, index: 2)
        var e = UInt32(experts)
        var h = UInt32(hidden)
        encoder.setBytes(&e, length: 4, index: 3)
        encoder.setBytes(&h, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            Self.threadgroups(rows: experts), threadsPerThreadgroup: Self.threadsPerThreadgroup)
        encoder.releaseEncoder()
    }

    /// Chooses `topK` experts on `sigmoid(logits) + bias` (ties to the lower
    /// id) and writes them best first to `ids` (`uint32[topK]`), with
    /// `weights` (`float[topK]`) the unbiased sigmoid of each, normalized over
    /// the chosen ones and times `routeScale`. `bias` is `float[experts]`, or
    /// nil for none.
    func encodeRouterSelect(
        commandBuffer: MTLCommandBuffer, logits: MTLBuffer, bias: MTLBuffer?,
        ids: MTLBuffer, weights: MTLBuffer, experts: Int, topK: Int, routeScale: Float
    ) throws {
        precondition(
            experts > 0 && experts <= Self.routerMaxExperts,
            "router select takes 1...\(Self.routerMaxExperts) experts, got \(experts)")
        precondition(
            topK > 0 && topK <= min(experts, Self.routerMaxTopK),
            "router select takes topK 1...min(experts, \(Self.routerMaxTopK)), got \(topK)")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(routerSelectPipeline)
        encoder.setBuffer(logits, offset: 0, index: 0)
        // Unread when hasBias is 0, but the slot still needs a buffer.
        encoder.setBuffer(bias ?? logits, offset: 0, index: 1)
        encoder.setBuffer(ids, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        var e = UInt32(experts)
        var k = UInt32(topK)
        var scale = routeScale
        var hasBias: UInt32 = bias == nil ? 0 : 1
        encoder.setBytes(&e, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&scale, length: 4, index: 6)
        encoder.setBytes(&hasBias, length: 4, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// The stacked expert tensors of one layer, as the checkpoint lays them out.
    struct ExpertWeights {
        var format: Inkling2ExpertFormat
        /// `[E, 2*nFF, hidden]` packed, gate and up interleaved by row.
        var w13: MTLBuffer
        /// `[E, 2*nFF, hidden/block]`.
        var w13Scales: MTLBuffer
        /// `[E, hidden, nFF]` packed.
        var w2: MTLBuffer
        /// `[E, hidden, nFF/block]`.
        var w2Scales: MTLBuffer
        /// `float[E]` outer scales for w13 and w2 (NVFP4); any buffer for MXFP8.
        var w13Outer: MTLBuffer
        var w2Outer: MTLBuffer
        var hidden: Int
        var nFF: Int
    }

    /// `h[k, :] = situ(gate_{ids[k]} . x, up_{ids[k]} . x)` for `k < topK`.
    /// `ids` is `uint32[topK]`; `h` is half `[topK, nFF]`.
    func encodeGateUpSitu(
        commandBuffer: MTLCommandBuffer, experts: ExpertWeights,
        ids: MTLBuffer, topK: Int, x: MTLBuffer, h: MTLBuffer,
        situBeta: Float, situLinearBeta: Float
    ) throws {
        Self.checkShape(experts.format, cols: experts.hidden, offset: 0)
        guard let encoder = commandBuffer.timedComputeEncoder(),
            let pipeline = gateUpPipelines[experts.format]
        else { throw MetalError.commandEncoderFailed }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(experts.w13, offset: 0, index: 0)
        encoder.setBuffer(experts.w13Scales, offset: 0, index: 1)
        encoder.setBuffer(experts.w13Outer, offset: 0, index: 2)
        encoder.setBuffer(ids, offset: 0, index: 3)
        encoder.setBuffer(x, offset: 0, index: 4)
        encoder.setBuffer(h, offset: 0, index: 5)
        var nFF = UInt32(experts.nFF)
        var hidden = UInt32(experts.hidden)
        var beta = situBeta
        var lb = situLinearBeta
        encoder.setBytes(&nFF, length: 4, index: 6)
        encoder.setBytes(&hidden, length: 4, index: 7)
        encoder.setBytes(&beta, length: 4, index: 8)
        encoder.setBytes(&lb, length: 4, index: 9)
        encoder.dispatchThreadgroups(
            Self.threadgroups(rows: experts.nFF, height: topK),
            threadsPerThreadgroup: Self.threadsPerThreadgroup)
        encoder.releaseEncoder()
    }

    /// `y = sum_k weights[k] * (down_{ids[k]} . h[k, :])`. `weights` is
    /// `float[topK]`, the routing weights already normalized and scaled; `y` is
    /// half `[hidden]`.
    func encodeDownCombine(
        commandBuffer: MTLCommandBuffer, experts: ExpertWeights,
        ids: MTLBuffer, weights: MTLBuffer, topK: Int, h: MTLBuffer, y: MTLBuffer
    ) throws {
        Self.checkShape(experts.format, cols: experts.nFF, offset: 0)
        guard let encoder = commandBuffer.timedComputeEncoder(),
            let pipeline = downPipelines[experts.format]
        else { throw MetalError.commandEncoderFailed }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(experts.w2, offset: 0, index: 0)
        encoder.setBuffer(experts.w2Scales, offset: 0, index: 1)
        encoder.setBuffer(experts.w2Outer, offset: 0, index: 2)
        encoder.setBuffer(ids, offset: 0, index: 3)
        encoder.setBuffer(weights, offset: 0, index: 4)
        encoder.setBuffer(h, offset: 0, index: 5)
        encoder.setBuffer(y, offset: 0, index: 6)
        var hidden = UInt32(experts.hidden)
        var nFF = UInt32(experts.nFF)
        var k = UInt32(topK)
        encoder.setBytes(&hidden, length: 4, index: 7)
        encoder.setBytes(&nFF, length: 4, index: 8)
        encoder.setBytes(&k, length: 4, index: 9)
        encoder.dispatchThreadgroups(
            Self.threadgroups(rows: experts.hidden),
            threadsPerThreadgroup: Self.threadsPerThreadgroup)
        encoder.releaseEncoder()
    }
}
