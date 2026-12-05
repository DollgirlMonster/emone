import Foundation
import Metal

@frozen
public struct MoEExpertOffsets {
    public var gateWOff: UInt32
    public var gateSOff: UInt32
    public var gateBOff: UInt32
    public var upWOff: UInt32
    public var upSOff: UInt32
    public var upBOff: UInt32
    public var downWOff: UInt32
    public var downSOff: UInt32
    public var downBOff: UInt32

    public init(
        gateWOff: UInt32, gateSOff: UInt32, gateBOff: UInt32,
        upWOff: UInt32, upSOff: UInt32, upBOff: UInt32,
        downWOff: UInt32, downSOff: UInt32, downBOff: UInt32
    ) {
        self.gateWOff = gateWOff
        self.gateSOff = gateSOff
        self.gateBOff = gateBOff
        self.upWOff = upWOff
        self.upSOff = upSOff
        self.upBOff = upBOff
        self.downWOff = downWOff
        self.downSOff = downSOff
        self.downBOff = downBOff
    }
}

final class MoE {
    /// `EMONE_MOE_P1_VARIANT` (read once), a comma list. `base` selects the
    /// pre-r16 decode phase-1 kernel (r16 is the default). The resident-prefill
    /// rows phase 1 reads x from device memory (`moe_phase1_p1_rows_dev`) by
    /// default, like r16; `rows_base` selects the previous kernel, where every
    /// simdgroup staged all of x in threadgroup memory. Same buffers, dispatch
    /// and per-row arithmetic. EXPERIMENT: `subset_dev` (partial-residency
    /// decode phase 1) swaps in the same change there.
    static let phase1Variants: Set<String> = Set(
        (ProcessInfo.processInfo.environment["EMONE_MOE_P1_VARIANT"] ?? "")
            .split(separator: ",").map { String($0) })

    /// The largest expert count `encodeRouter` accepts, and therefore the size
    /// the router-logits scratch has to cover.
    ///
    /// The allocation and `encodeRouter`'s guard are two halves of one
    /// contract and must move together. They did not: the guard was raised to
    /// 512 "for Qwen3.8-Flash-Next" with a comment calling the old 256 "a
    /// conservative guard rather than a width limit", while the scratch stayed
    /// 256 floats. At 512 experts the router GEMV writes and the selector reads
    /// 2048 bytes through a 1024-byte `MTLBuffer` — out of bounds relative to
    /// the buffer's declared length, and non-faulting only because the driver's
    /// allocation is page-granular. That is undefined behaviour that happens to
    /// work, on a pinned model, on every layer and every token.
    static let maxRouterExperts = 512
    /// Experts one routed dispatch serves — the architecture's `topKExperts`,
    /// supplied at init. It sizes the routed argument buffer and every
    /// per-dispatch validation; nothing may assume the literal 8 (the
    /// Qwen3.5-MoE value) because Qwen3.8-Flash-Next routes top-10. The Metal
    /// side is currently compiled for k = 8 (`moe_phase2_reduce_k8` and the
    /// argument-buffer encoder length); init refuses anything else so a new
    /// k arrives as explicit kernel work, never as silent misexecution.
    let maxStreamedExperts: Int

    private let realDecodeD: UInt32
    private let realDecodeF: UInt32
    /// The k baked into the specialized pipelines. This was a constant 8 --
    /// the value every shipping model used -- which made the specialization
    /// silently wrong for a family that shares those hidden dimensions but
    /// routes to a different number of experts: phase 1 simply never wrote
    /// the slots past 8, and the reduce summed zeros for them. It is the
    /// model's own top-k now, and `useRealDecodeConstants` checks it.
    private let realDecodeTopK: UInt32
    private let realDecodeNumExperts: UInt32

    private let routerGemvPSO: MTLComputePipelineState
    private let routerGemvSpecializedPSO: MTLComputePipelineState
    private let routerSelectK8PSO: MTLComputePipelineState
    private let routerSelectK8SpecializedPSO: MTLComputePipelineState
    /// Used when top-k is not 8. The k8 kernel stays the golden path.
    private let routerSelectKNPSO: MTLComputePipelineState
    /// One-simdgroup top-k for k != 8, same order as the serial kernel.
    /// Default on: both Qwen3.8 goldens are byte-identical with it, and it
    /// takes the router pair (real + next-layer probe) from 11.0 to 3.8
    /// ms/token because the serial kernel's insertion sort over 512 logits
    /// was the router's cost, not the GEMV. EMONE_ROUTER_TOPK_SIMD=0 restores
    /// the serial kernel.
    private let routerSelectKNSimdPSO: MTLComputePipelineState?
    private let routerTopKSimd: Bool
    /// `encodeRouterRows`: `router_gemv_r4` and the simd selector over a
    /// verify pass's rows, generic and specialized like the one-row pair.
    private let routerGemvRowsPSO: MTLComputePipelineState
    private let routerGemvRowsSpecializedPSO: MTLComputePipelineState
    private let routerSelectKNSimdRowsPSO: MTLComputePipelineState?
    /// `[maxRouterRows, maxRouterExperts]` float logits for `encodeRouterRows`.
    private let routerRowsLogits: MTLBuffer
    /// Rows one `encodeRouterRows` call may carry.
    static let maxRouterRows = 16
    private let residencyClassifyPSO: MTLComputePipelineState
    private let resolveResidentPSO: MTLComputePipelineState
    /// Row-batched phase 1 / phase 2 (`encodeRoutedRows`); nil for a family
    /// they do not cover (other than 4-bit experts, or top-k other than 8).
    private let rowsPhase1PSO: MTLComputePipelineState?
    private let rowsPhase2PSO: MTLComputePipelineState?
    private let rowsPhase1SpecializedPSO: MTLComputePipelineState?
    private let rowsPhase2SpecializedPSO: MTLComputePipelineState?
    /// The same stages with several outputs per simdgroup
    /// (`moe_phase1_p1_rows_dev_wide`, `moe_phase2_down_reduce_k8_rows_wide`),
    /// for a verify block; same per-row arithmetic.
    private let rowsWidePhase1PSO: MTLComputePipelineState?
    private let rowsWidePhase2PSO: MTLComputePipelineState?
    private let rowsWidePhase1SpecializedPSO: MTLComputePipelineState?
    private let rowsWidePhase2SpecializedPSO: MTLComputePipelineState?
    /// Gate/up rows per simdgroup and down rows per threadgroup of the wide
    /// kernels; `kMoERowsWideNF` / `kMoERowsWideND` in moe.metal.
    static let rowsWideGateUpRows = 4
    static let rowsWideDownRows = 8
    /// Rows one `encodeRoutedRows` call may carry: the kernels' argument
    /// struct holds 512 pointers.
    static let maxRoutedRows = 64
    private let routerLogits: MTLBuffer
    private let phase1U16PSO: MTLComputePipelineState
    private let phase1U16SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetU16PSO: MTLComputePipelineState
    private let phase1SubsetU16SpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8PSO: MTLComputePipelineState
    private let phase2ReduceK8SpecializedPSO: MTLComputePipelineState
    /// Used when top-k is not 8; the k8 kernels stay the golden path.
    private let phase2ReduceKNPSO: MTLComputePipelineState
    private let routedArgEncoder: MTLArgumentEncoder
    private let reusableRoutedArgBuffer: MTLBuffer
    private let alwaysReadyIOStatus: MTLBuffer

    /// `specializedD`/`specializedF`/`specializedNumExperts` describe the
    /// production shape this instance specializes for (the specialized
    /// defaults 2816/704/128 predate Qwen-only support; Qwen 3.6 passes
    /// 2048/512/256). `siluActivation` selects the expert FFN activation
    /// (false = gelu_pytorch_tanh, true = silu).
    init(
        context: MetalContext,
        routerTopKSimd: Bool = true,
        siluActivation: Bool = false,
        routedWeightBits: Int = 4,
        routerWeightBits: Int = 8,
        eventGatedIO: Bool = false,
        specializedD: UInt32 = 2816,
        specializedF: UInt32 = 704,
        specializedNumExperts: UInt32 = 128,
        topKExperts: Int = 8
    ) throws {
        self.routerTopKSimd = routerTopKSimd
        self.realDecodeD = specializedD
        self.realDecodeF = specializedF
        self.realDecodeTopK = UInt32(topKExperts)
        self.realDecodeNumExperts = specializedNumExperts
        // 16 is the argument buffer's blob-array extent (kMaxStreamedExperts
        // in moe.metal). Router select and phase-2 reduce both have k != 8
        // variants; see docs/qwen38-flash-next-port.md.
        //
        // `0` is a real value: a dense model has no routed experts, so it has
        // no router to score and no routed FFN to run. The runtime is still
        // constructed -- the argument buffers are per-runner scratch and the
        // pipelines are built once here -- and every routed stage is skipped
        // when the model has no experts, so this specialization is never
        // dispatched. The shader's own arrays are sized by the fixed
        // `kMaxStreamedExperts` rather than by this constant, so a zero needs
        // no kernel variant.
        precondition(
            (0...16).contains(topKExperts),
            "top-\(topKExperts) exceeds the routed argument buffer's "
                + "expert slots (16)")
        self.maxStreamedExperts = topKExperts
        precondition([4, 8].contains(routedWeightBits))
        // 16 means the router is unquantized bf16; the shader branches on it.
        precondition([4, 8, 16].contains(routerWeightBits))
        let activationConstants: [MetalFunctionConstant] =
            siluActivation
            ? [MetalFunctionConstant(index: 4, value: .bool(true))]
            : []
        let weightConstants =
            routedWeightBits == 4
            ? []
            : [
                MetalFunctionConstant(index: 5, value: .uint32(UInt32(routedWeightBits)))
            ]
        let ioConstants = [MetalFunctionConstant(index: 6, value: .bool(eventGatedIO))]
        let moeConstants: [MetalFunctionConstant] =
            [
                MetalFunctionConstant(index: 0, value: .uint32(specializedD)),
                MetalFunctionConstant(index: 1, value: .uint32(specializedF)),
                MetalFunctionConstant(index: 2, value: .uint32(realDecodeTopK)),
                MetalFunctionConstant(index: 3, value: .bool(true)),
            ] + activationConstants + weightConstants + ioConstants
        let routerConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 40, value: .uint32(specializedNumExperts)),
            MetalFunctionConstant(index: 41, value: .uint32(specializedD)),
            MetalFunctionConstant(index: 42, value: .uint32(realDecodeTopK)),
            MetalFunctionConstant(index: 43, value: .bool(true)),
            MetalFunctionConstant(index: 44, value: .uint32(UInt32(routerWeightBits))),
        ]
        let routerName = "router_gemv_r4"
        self.routerGemvPSO = try context.pipeline(
            routerName,
            constants: [
                MetalFunctionConstant(
                    index: 44,
                    value: .uint32(UInt32(routerWeightBits)))
            ],
            maxTotalThreadsPerThreadgroup: 512)
        self.routerGemvSpecializedPSO = try context.pipeline(
            routerName,
            constants: routerConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerSelectK8PSO = try context.pipeline("router_topk_select_k8")
        self.routerSelectK8SpecializedPSO = try context.pipeline(
            "router_topk_select_k8",
            constants: routerConstants)
        self.routerSelectKNPSO = try context.pipeline("router_topk_select_kn")
        self.routerSelectKNSimdPSO = try? context.pipeline("router_topk_select_kn_simd")
        self.routerGemvRowsPSO = try context.pipeline(
            "router_gemv_r4_rows",
            constants: [
                MetalFunctionConstant(index: 44, value: .uint32(UInt32(routerWeightBits)))
            ],
            maxTotalThreadsPerThreadgroup: 512)
        self.routerGemvRowsSpecializedPSO = try context.pipeline(
            "router_gemv_r4_rows", constants: routerConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerSelectKNSimdRowsPSO = try? context.pipeline("router_topk_select_kn_simd_rows")
        self.residencyClassifyPSO = try context.pipeline("moe_classify_expert_residency")
        self.resolveResidentPSO = try context.pipeline("moe_resolve_resident_experts")
        // The 4-bit routed decode phase 1 runs on the 16-row kernel that reads
        // x from device memory. The older kernel had every simdgroup stage all
        // of x into threadgroup memory and then barrier, 16 times per
        // threadgroup. Same buffers, dispatch and per-row arithmetic:
        // byte-identical acts in `EmoneBench p1` and an identical qwen36-4
        // golden. M1 Max: 94 -> 37 us per launch; warm decode +16% short,
        // +15% 8k, +9% 32k. EMONE_MOE_P1_VARIANT=base selects the older kernel.
        let phase1Name =
            routedWeightBits == 4
            ? (Self.phase1Variants.contains("base")
                ? "moe_phase1_gate_up_act_u16load" : "moe_phase1_gate_up_act_u16load_r16")
            : "moe_affine_phase1_gate_up_act"
        let phase1SubsetName =
            routedWeightBits == 4
            ? (Self.phase1Variants.contains("subset_dev")
                ? "moe_phase1_p1_subset_dev" : "moe_phase1_gate_up_act_subset_u16load")
            : "moe_affine_phase1_gate_up_act_subset"
        let phase2Name =
            routedWeightBits == 4
            ? "moe_phase2_down_reduce_k8" : "moe_affine_phase2_down_reduce_k8"
        self.phase1U16PSO = try context.pipeline(
            phase1Name, constants: activationConstants + weightConstants + ioConstants)
        self.phase1U16SpecializedPSO = try context.pipeline(
            phase1Name,
            constants: moeConstants)
        self.phase1SubsetU16PSO = try context.pipeline(
            phase1SubsetName, constants: activationConstants + weightConstants + ioConstants)
        self.phase1SubsetU16SpecializedPSO = try context.pipeline(
            phase1SubsetName,
            constants: moeConstants)
        self.phase2ReduceK8PSO = try context.pipeline(
            phase2Name, constants: weightConstants + ioConstants)
        let phase2KNName =
            routedWeightBits == 4
            ? "moe_phase2_down_reduce_kn" : "moe_affine_phase2_down_reduce_kn"
        self.phase2ReduceKNPSO = try context.pipeline(
            phase2KNName, constants: weightConstants + ioConstants)
        self.phase2ReduceK8SpecializedPSO = try context.pipeline(
            phase2Name,
            constants: moeConstants)
        if routedWeightBits == 4, topKExperts == 8, !eventGatedIO {
            let generic = activationConstants + weightConstants + ioConstants
            let rowsName =
                Self.phase1Variants.contains("rows_base")
                ? "moe_phase1_gate_up_act_u16load_rows" : "moe_phase1_p1_rows_dev"
            self.rowsPhase1PSO = try context.pipeline(rowsName, constants: generic)
            self.rowsPhase2PSO = try context.pipeline(
                "moe_phase2_down_reduce_k8_rows", constants: generic)
            self.rowsPhase1SpecializedPSO = try context.pipeline(rowsName, constants: moeConstants)
            self.rowsPhase2SpecializedPSO = try context.pipeline(
                "moe_phase2_down_reduce_k8_rows", constants: moeConstants)
            self.rowsWidePhase1PSO = try context.pipeline(
                "moe_phase1_p1_rows_dev_wide", constants: generic)
            self.rowsWidePhase2PSO = try context.pipeline(
                "moe_phase2_down_reduce_k8_rows_wide", constants: generic)
            self.rowsWidePhase1SpecializedPSO = try context.pipeline(
                "moe_phase1_p1_rows_dev_wide", constants: moeConstants)
            self.rowsWidePhase2SpecializedPSO = try context.pipeline(
                "moe_phase2_down_reduce_k8_rows_wide", constants: moeConstants)
        } else {
            self.rowsPhase1PSO = nil
            self.rowsPhase2PSO = nil
            self.rowsPhase1SpecializedPSO = nil
            self.rowsPhase2SpecializedPSO = nil
            self.rowsWidePhase1PSO = nil
            self.rowsWidePhase2PSO = nil
            self.rowsWidePhase1SpecializedPSO = nil
            self.rowsWidePhase2SpecializedPSO = nil
        }

        guard
            let logits = context.device.makeBuffer(
                length: Int(Self.maxRouterExperts) * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let rowsLogits = context.device.makeBuffer(
                length: Self.maxRouterRows * Int(Self.maxRouterExperts)
                    * MemoryLayout<Float>.stride,
                options: .storageModePrivate),
            let readyStatus = context.device.makeBuffer(
                length: MemoryLayout<UInt32>.stride,
                options: .storageModeShared),
            let phase1Function = context.library.makeFunction(name: phase1Name)
        else {
            throw MetalError.noDevice
        }
        self.routerLogits = logits
        self.routerRowsLogits = rowsLogits
        readyStatus.contents().storeBytes(of: UInt32(1), as: UInt32.self)
        self.alwaysReadyIOStatus = readyStatus
        self.routedArgEncoder = phase1Function.makeArgumentEncoder(bufferIndex: 0)
        guard
            let reusable = context.device.makeBuffer(
                length: routedArgEncoder.encodedLength,
                options: .storageModeShared)
        else {
            throw MetalError.noDevice
        }
        self.reusableRoutedArgBuffer = reusable
    }

    func encodeRouter(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        biases: MTLBuffer, biasesOffset: Int = 0,
        hidden: MTLBuffer,
        effectiveScale: MTLBuffer, effectiveScaleOffset: Int = 0,
        perExpertScale: MTLBuffer, perExpertScaleOffset: Int = 0,
        outIndices: MTLBuffer,
        outWeights: MTLBuffer,
        numExperts: UInt32,
        d: UInt32,
        topK: UInt32
    ) throws {
        precondition(d.isMultiple(of: UInt32(Quantization.groupSize)))
        // Expert ids are UInt32 end to end (ExpertResidencyTable) and the
        // kernels read num_experts dynamically, so the guard is a real width
        // limit on the scratch, not a conservative one: see `maxRouterExperts`.
        precondition(
            numExperts <= Self.maxRouterExperts,
            "encodeRouter: numExperts \(numExperts) exceeds the router-logits scratch (\(Self.maxRouterExperts))"
        )
        // The scratch is sized for the maximum above, but this is the check that
        // would have caught the two drifting apart in the first place.
        precondition(
            routerLogits.length >= Int(numExperts) * MemoryLayout<Float>.stride,
            "encodeRouter: routerLogits must cover [numExperts] Float (allocated \(routerLogits.length) bytes, need \(Int(numExperts) * MemoryLayout<Float>.stride))"
        )
        precondition(topK == UInt32(maxStreamedExperts))
        // K16: `router_gemv_r4` multiplies every hidden element by
        // `effective_scale[idx]` and `router_topk_select_k8` multiplies every
        // weight by `per_expert_scale[expert]`. Qwen 3.6 has no router scale
        // tensors, so the runner synthesizes 1.0-filled buffers for both —
        // they must always be supplied with at least the addressed element
        // count, never nil/undersized, or the kernels read out of bounds.
        precondition(
            effectiveScale.length >= Int(d) * MemoryLayout<UInt16>.stride,
            "encodeRouter: effectiveScale must cover [d] BF16 (runner synthesizes a 1.0 buffer for Qwen; the kernel always reads it)"
        )
        precondition(
            perExpertScale.length >= Int(numExperts) * MemoryLayout<UInt16>.stride,
            "encodeRouter: perExpertScale must cover [numExperts] BF16 (runner synthesizes a 1.0 buffer for Qwen; router_topk_select_k8 always dereferences it)"
        )

        var expertCount = numExperts
        var dimension = d
        let useSpecialized =
            numExperts == realDecodeNumExperts
            && d == realDecodeD
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useSpecialized ? routerGemvSpecializedPSO : routerGemvPSO)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(hidden, offset: 0, index: 3)
        encoder.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
        encoder.setBuffer(routerLogits, offset: 0, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(numExperts) + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.releaseEncoder()

        guard let selector = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        // The one-simdgroup selector serves every k, k == 8 included: the k8
        // kernel is the same single-thread insertion sort, and the simd
        // kernel reproduces its order exactly (checked byte-identical on the
        // AgentWorld goldens, top-8 over 256 experts).
        let usesSimdSelector = routerTopKSimd && expertCount <= 1024 && routerSelectKNSimdPSO != nil
        let selectPipeline: MTLComputePipelineState
        if usesSimdSelector, let simd = routerSelectKNSimdPSO {
            selectPipeline = simd
        } else if maxStreamedExperts == 8 {
            selectPipeline = useSpecialized ? routerSelectK8SpecializedPSO : routerSelectK8PSO
        } else {
            selectPipeline = routerSelectKNPSO
        }
        selector.setComputePipelineState(selectPipeline)
        selector.setBuffer(routerLogits, offset: 0, index: 0)
        selector.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
        selector.setBuffer(outIndices, offset: 0, index: 2)
        selector.setBuffer(outWeights, offset: 0, index: 3)
        selector.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
        if maxStreamedExperts != 8 || usesSimdSelector {
            var k = UInt32(maxStreamedExperts)
            selector.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 5)
        }
        selector.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        selector.releaseEncoder()
    }

    /// `encodeRouter` for `rows` hidden rows at once, as a verify pass needs:
    /// each row's logits and picks are the bits decode's one-row router writes
    /// for that hidden (`router_gemv_r4_rows` and
    /// `router_topk_select_kn_simd_rows` run the same bodies per row), with
    /// row r's picks at `outIndices[r * topK ...]` / `outWeights[r * topK ...]`.
    /// Returns false, encoding nothing, where decode would not run the simd
    /// selector -- the rows path has no serial-selector counterpart -- or the
    /// rows do not fit the scratch.
    func encodeRouterRows(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        biases: MTLBuffer, biasesOffset: Int = 0,
        hidden: MTLBuffer, hiddenStrideElements: Int,
        effectiveScale: MTLBuffer, effectiveScaleOffset: Int = 0,
        perExpertScale: MTLBuffer, perExpertScaleOffset: Int = 0,
        outIndices: MTLBuffer, outWeights: MTLBuffer,
        rows: Int, numExperts: UInt32, d: UInt32, topK: UInt32
    ) throws -> Bool {
        guard let selectRows = routerSelectKNSimdRowsPSO, routerSelectKNSimdPSO != nil,
            routerTopKSimd, numExperts <= 1024, numExperts <= Self.maxRouterExperts,
            (1...Self.maxRouterRows).contains(rows), hiddenStrideElements >= Int(d),
            topK == UInt32(maxStreamedExperts), d.isMultiple(of: UInt32(Quantization.groupSize))
        else { return false }
        var expertCount = numExperts
        var dimension = d
        var stride = UInt32(hiddenStrideElements)
        var k = topK
        let useSpecialized = numExperts == realDecodeNumExperts && d == realDecodeD
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useSpecialized ? routerGemvRowsSpecializedPSO : routerGemvRowsPSO)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(hidden, offset: 0, index: 3)
        encoder.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
        encoder.setBuffer(routerRowsLogits, offset: 0, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.setBytes(&stride, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(numExperts) + 3) / 4, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.releaseEncoder()
        guard let selector = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        selector.setComputePipelineState(selectRows)
        selector.setBuffer(routerRowsLogits, offset: 0, index: 0)
        selector.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
        selector.setBuffer(outIndices, offset: 0, index: 2)
        selector.setBuffer(outWeights, offset: 0, index: 3)
        selector.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
        selector.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 5)
        selector.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        selector.releaseEncoder()
        return true
    }

    func makeRoutedArgumentBuffer(
        routedBlobs: [MTLBuffer],
        topK: UInt32,
        routedBufferOffsets: [Int]? = nil
    ) -> MTLBuffer? {
        validate(routedBlobs: routedBlobs, topK: topK)
        guard
            let buffer = routedBlobs.first?.device.makeBuffer(
                length: routedArgEncoder.encodedLength,
                options: .storageModeShared)
        else {
            return nil
        }
        encodeRoutedArgumentBuffer(
            buffer, routedBlobs: routedBlobs,
            routedBufferOffsets: routedBufferOffsets)
        return buffer
    }

    func encodeResidencyClassification(
        commandBuffer: MTLCommandBuffer,
        topKIndices: MTLBuffer,
        residencyTable: MTLBuffer,
        hitCount: MTLBuffer,
        hitPositions: MTLBuffer,
        missCount: MTLBuffer,
        missPositions: MTLBuffer,
        missExperts: MTLBuffer,
        resolvedSlots: MTLBuffer,
        resolvedGenerations: MTLBuffer,
        topK: UInt32,
        numExperts: UInt32
    ) throws {
        precondition(topK <= UInt32(maxStreamedExperts))
        var topKValue = topK
        var expertCount = numExperts
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(residencyClassifyPSO)
        encoder.setBuffer(topKIndices, offset: 0, index: 0)
        encoder.setBuffer(residencyTable, offset: 0, index: 1)
        encoder.setBuffer(hitCount, offset: 0, index: 2)
        encoder.setBuffer(hitPositions, offset: 0, index: 3)
        encoder.setBuffer(missCount, offset: 0, index: 4)
        encoder.setBuffer(missPositions, offset: 0, index: 5)
        encoder.setBuffer(missExperts, offset: 0, index: 6)
        encoder.setBuffer(resolvedSlots, offset: 0, index: 7)
        encoder.setBuffer(resolvedGenerations, offset: 0, index: 8)
        encoder.setBytes(&topKValue, length: MemoryLayout<UInt32>.stride, index: 9)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 10)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Bytes of one routed argument buffer when a kernel writes it
    /// (`moe_resolve_resident_experts`): the shader's `RoutedBlobs` is an
    /// array of device pointers, one per pick.
    static let routedArgumentPointerStride = MemoryLayout<UInt64>.stride

    /// Resolve the router's picks to expert addresses on the GPU, into
    /// `routedArgBuffer`, and log the ids at `routeLogOffset`. The routed
    /// phase encoders that follow take `allResident:` instead of the picks.
    func encodeResolveResidentExperts(
        commandBuffer: MTLCommandBuffer,
        topKIndices: MTLBuffer,
        topKIndicesOffset: Int = 0,
        expertAddresses: MTLBuffer,
        routedArgBuffer: MTLBuffer,
        routedArgBufferOffset: Int = 0,
        routeLog: MTLBuffer,
        routeLogOffset: Int,
        topK: UInt32,
        numExperts: UInt32
    ) throws {
        precondition(
            routedArgBuffer.length
                >= routedArgBufferOffset + Int(topK) * Self.routedArgumentPointerStride
                && expertAddresses.length >= Int(numExperts) * MemoryLayout<UInt64>.stride
                && routeLog.length >= routeLogOffset + Int(topK) * MemoryLayout<UInt32>.stride)
        var topKValue = topK
        var expertCount = numExperts
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(resolveResidentPSO)
        encoder.setBuffer(topKIndices, offset: topKIndicesOffset, index: 0)
        encoder.setBuffer(expertAddresses, offset: 0, index: 1)
        encoder.setBuffer(routedArgBuffer, offset: routedArgBufferOffset, index: 2)
        encoder.setBuffer(routeLog, offset: routeLogOffset, index: 3)
        encoder.setBytes(&topKValue, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Whether `encodeRoutedRows` can run for these dimensions.
    func canEncodeRoutedRows(d: UInt32, f: UInt32) -> Bool {
        rowsPhase1PSO != nil && rowsPhase2PSO != nil
            && d <= 2816  // the kernels stage x in threadgroup memory (kMoEXMaxD)
    }

    /// Phase 1 and phase 2 of `rows` rows in one dispatch each, on pointers
    /// `encodeResolveResidentExperts` wrote for all of them (top-k = rows*8).
    /// Row r reads `x` and `residual` row r and pointers / weights
    /// [r*8, r*8+8), and writes `y` row r; `acts` is rows*8*f of scratch.
    /// Per row it is the single-row kernels' arithmetic.
    ///
    /// The offsets (bytes) place one call on a block of a longer chunk: row r
    /// of the call is row `xOffset / (d * 2) + r` of `x`, and so on, so a chunk
    /// past `maxRoutedRows` runs as several calls over disjoint blocks. Each
    /// call's arguments start at `routedArgOffset`; give each block its own
    /// argument and activation range, or the blocks serialize on them.
    ///
    /// `wide` runs the same arithmetic with several outputs per simdgroup
    /// (four gate/up rows; eight down rows per threadgroup), sharing the
    /// activation loads between them; the bytes written are the same.
    func encodeRoutedRows(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedArgOffset: Int = 0,
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer, xOffset: Int = 0,
        acts: MTLBuffer, actsOffset: Int = 0,
        routingWeights: MTLBuffer, routingWeightsOffset: Int = 0,
        residual: MTLBuffer, residualOffset: Int = 0,
        y: MTLBuffer, yOffset: Int = 0,
        rows: Int, d: UInt32, f: UInt32,
        allResident: [MTLBuffer],
        wide: Bool = false
    ) throws {
        let specialized = useRealDecodeConstants(d: d, f: f)
        // The wide kernels need whole blocks of outputs per simdgroup.
        let wide =
            wide && Int(f) % Self.rowsWideGateUpRows == 0
            && Int(d) % Self.rowsWideDownRows == 0
        let phase1PSO =
            wide
            ? (specialized ? rowsWidePhase1SpecializedPSO : rowsWidePhase1PSO)
            : (specialized ? rowsPhase1SpecializedPSO : rowsPhase1PSO)
        let phase2PSO =
            wide
            ? (specialized ? rowsWidePhase2SpecializedPSO : rowsWidePhase2PSO)
            : (specialized ? rowsPhase2SpecializedPSO : rowsPhase2PSO)
        guard let phase1 = phase1PSO, let phase2 = phase2PSO
        else { throw MetalError.commandEncoderFailed }
        let half = MemoryLayout<Float16>.stride
        precondition(
            rows > 0 && rows <= Self.maxRoutedRows
                && routedArgBuffer.length
                    >= routedArgOffset + 512 * Self.routedArgumentPointerStride
                && acts.length >= actsOffset + rows * 8 * Int(f) * half
                && routingWeights.length >= routingWeightsOffset + rows * 8 * half
                && x.length >= xOffset + rows * Int(d) * half
                && residual.length >= residualOffset + rows * Int(d) * half
                && y.length >= yOffset + rows * Int(d) * half)
        var dimension = d
        var intermediate = f
        var expertCount = UInt32(8)
        var offsets = routedOffsets
        guard let first = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        first.setComputePipelineState(phase1)
        first.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        first.useResources(allResident, usage: .read)
        first.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        first.setBuffer(x, offset: xOffset, index: 2)
        first.setBuffer(acts, offset: actsOffset, index: 3)
        first.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        first.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        first.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        if wide {
            // Eight simdgroups of `rowsWideGateUpRows` gate/up rows each.
            let perGroup = 8 * Self.rowsWideGateUpRows
            first.dispatchThreadgroups(
                MTLSize(width: (8 * Int(f) + perGroup - 1) / perGroup, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            first.dispatchThreadgroups(
                MTLSize(width: (8 * Int(f) + 15) / 16, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        }
        first.releaseEncoder()
        guard let second = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        second.setComputePipelineState(phase2)
        second.setBuffer(routedArgBuffer, offset: routedArgOffset, index: 0)
        second.useResources(allResident, usage: .read)
        second.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        second.setBuffer(acts, offset: actsOffset, index: 2)
        second.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        second.setBuffer(residual, offset: residualOffset, index: 4)
        second.setBuffer(y, offset: yOffset, index: 5)
        second.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
        second.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
        second.dispatchThreadgroups(
            MTLSize(
                width: wide ? Int(d) / Self.rowsWideDownRows : Int(d), height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        second.releaseEncoder()
    }

    /// An argument buffer with no views encoded yet, for callers that
    /// re-encode per use via `writeRoutedArgumentBuffer`.
    func makeEmptyRoutedArgumentBuffer(device: MTLDevice) -> MTLBuffer? {
        device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared)
    }

    /// Re-encode the views of an argument buffer created by
    /// `makeRoutedArgumentBuffer`. The caller owns the hazard: the buffer must
    /// not be rewritten while a committed command still reads it.
    func writeRoutedArgumentBuffer(
        _ buffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        topK: UInt32,
        routedBufferOffsets: [Int]? = nil
    ) {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(
            buffer, routedBlobs: routedBlobs,
            routedBufferOffsets: routedBufferOffsets)
    }

    func makeReusedRoutedArgumentBuffer(
        routedBlobs: [MTLBuffer],
        topK: UInt32,
        routedBufferOffsets: [Int]? = nil
    ) -> MTLBuffer {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(
            reusableRoutedArgBuffer, routedBlobs: routedBlobs,
            routedBufferOffsets: routedBufferOffsets)
        return reusableRoutedArgBuffer
    }

    func encodeRoutedPersistentPhase1U16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        xOffset: Int = 0,
        acts: MTLBuffer,
        actsOffset: Int = 0,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0,
        allResident: [MTLBuffer]? = nil
    ) throws {
        var dimension = d
        var intermediate = f
        var expertCount = topK
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useRealDecodeConstants(d: d, f: f)
                ? phase1U16SpecializedPSO
                : phase1U16PSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        use(routedBlobs: routedBlobs, allResident: allResident, topK: topK, on: encoder)
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(
            ioStatus ?? alwaysReadyIOStatus,
            offset: ioStatus == nil ? 0 : ioStatusOffset,
            index: 7)
        // Phase-1 uses 16 rows per threadgroup (threadgroup-staged x), so the
        // dispatch is (topK*f)/16 groups of 512 threads.
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(topK * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    func encodeRoutedPersistentPhase1SubsetU16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        activeSlots: MTLBuffer,
        activeSlotIndices: [UInt32],
        activeCount: UInt32,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0
    ) throws {
        guard activeCount > 0 else { return }
        validate(routedBlobs: routedBlobs, topK: topK)
        precondition(activeSlotIndices.count == Int(activeCount))
        var dimension = d
        var intermediate = f
        var expertCount = topK
        var active = activeCount
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetU16SpecializedPSO
                : phase1SubsetU16PSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for slot in activeSlotIndices {
            encoder.useResource(routedBlobs[Int(slot)], usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(activeSlots, offset: 0, index: 7)
        encoder.setBytes(&active, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.setBuffer(
            ioStatus ?? alwaysReadyIOStatus,
            offset: ioStatus == nil ? 0 : ioStatusOffset,
            index: 9)
        // Phase-1 uses 16 rows per threadgroup (threadgroup-staged x).
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    func encodeRoutedPersistentPhase2Reduce(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        acts: MTLBuffer,
        actsOffset: Int = 0,
        routingWeights: MTLBuffer,
        routingWeightsOffset: Int = 0,
        residual: MTLBuffer,
        residualOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0,
        allResident: [MTLBuffer]? = nil
    ) throws {
        var dimension = d
        var intermediate = f
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            maxStreamedExperts == 8
                ? (useRealDecodeConstants(d: d, f: f)
                    ? phase2ReduceK8SpecializedPSO
                    : phase2ReduceK8PSO)
                : phase2ReduceKNPSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        use(routedBlobs: routedBlobs, allResident: allResident, topK: topK, on: encoder)
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: actsOffset, index: 2)
        encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        encoder.setBuffer(residual, offset: residualOffset, index: 4)
        encoder.setBuffer(y, offset: yOffset, index: 5)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.setBuffer(
            ioStatus ?? alwaysReadyIOStatus,
            offset: ioStatus == nil ? 0 : ioStatusOffset,
            index: 8)
        // One simdgroup per expert slot. The kn kernel has no sg >= k guard
        // precisely because the launch width says k, so this must stay in
        // step with it: 32 lanes x k.
        if maxStreamedExperts != 8 {
            var k = UInt32(maxStreamedExperts)
            encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 9)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(d), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: 32 * maxStreamedExperts,
                height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Declares what the argument buffer points at: the picks themselves, or
    /// -- when a kernel resolved them (`encodeResolveResidentExperts`) and the
    /// CPU never saw which -- every slot of the layer.
    private func use(
        routedBlobs: [MTLBuffer], allResident: [MTLBuffer]?, topK: UInt32,
        on encoder: MTLComputeCommandEncoder
    ) {
        if let allResident {
            precondition(topK == UInt32(maxStreamedExperts))
            encoder.useResources(allResident, usage: .read)
        } else {
            validate(routedBlobs: routedBlobs, topK: topK)
            for buffer in routedBlobs { encoder.useResource(buffer, usage: .read) }
        }
    }

    private func validate(routedBlobs: [MTLBuffer], topK: UInt32) {
        precondition(topK == UInt32(maxStreamedExperts))
        precondition(routedBlobs.count == Int(topK))
    }

    private func encodeRoutedArgumentBuffer(
        _ buffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedBufferOffsets: [Int]?
    ) {
        precondition(
            routedBufferOffsets == nil
                || routedBufferOffsets?.count == routedBlobs.count)
        routedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for (index, blob) in routedBlobs.enumerated() {
            routedArgEncoder.setBuffer(
                blob,
                offset: routedBufferOffsets?[index] ?? 0,
                index: index)
        }
    }

    private func useRealDecodeConstants(d: UInt32, f: UInt32) -> Bool {
        d == realDecodeD && f == realDecodeF
    }
}
