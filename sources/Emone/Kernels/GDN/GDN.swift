import Foundation
import Metal

/// Gated-DeltaNet linear attention kernels (Qwen 3.6 layers with layer-mask
/// value 2). Wraps the `gdn.metal` module: causal depthwise conv + SiLU,
/// per-head q/k norm with the delta-rule scales folded in, the gated delta
/// recurrence (decode step and chunked prefill), and the gated output norm.
///
/// Buffer layouts follow the projection outputs directly:
///  - `mixed_qkv` / `conv_out` rows: `[q: Hk*Dk][k: Hk*Dk][v: Hv*Dv]`
///  - recurrent state: FP32 `[Hv, Dv, Dk]` (owned by `GDNStateManager`)
///  - conv tail: FP16 `[convKernel - 1, convDim]`
final class GDN {
    // K18: threadgroup size for gdn_qk_norm / gdn_gated_norm. Passed to the
    // kernels as function constant 95 AND used for the dispatch below, so the
    // SIMD-partial count in the shader can never drift from the dispatch.
    private static let normThreadsPerGroup: UInt32 = 128

    private let convDecodePSO: MTLComputePipelineState
    private let convPrefillPSO: MTLComputePipelineState
    /// `gdn_conv_mix_rows`: the prefill conv in decode's summation order.
    private let convRowsPSO: MTLComputePipelineState
    private let convTailUpdatePSO: MTLComputePipelineState
    private let convTailCheckpointPSO: MTLComputePipelineState
    /// `gdn_conv_tail_rows_checkpoint`: the tail after each row of a block.
    private let convTailRowsCheckpointPSO: MTLComputePipelineState
    private let qkNormPSO: MTLComputePipelineState
    private let deltaDecodePSO: MTLComputePipelineState
    private let deltaPrefillPSO: MTLComputePipelineState
    /// `gdn_delta_step_rows<ROWS, Dk / 32>` by ROWS (2, 4): the sequential
    /// prefill recurrence with ROWS value rows a simdgroup, the same bits.
    private let deltaRowsPSOs: [Int: MTLComputePipelineState]
    /// Value rows a simdgroup carries in a verify block's (`stepwise`)
    /// sequential recurrence: 1 = `gdn_delta_step_prefill`, 2 or 4 =
    /// `gdn_delta_step_rows`; tests set it. A count without a pipeline, or
    /// one that does not divide `valueHeadDim / 4`, takes the one-row kernel.
    /// Other sequential prefill takes `prefillRowsPerSimd`.
    var stepRowsPerSimd = GDN.stepRowsDefault
    /// `EMONE_GDN_STEP_ROWS=1|2|4`; unset, 4. Measured (M1 Max, c2948bd,
    /// usual prompts, every answer identical): the recurrence of a 16-row
    /// verify block 8.22 -> 3.22 GPU ms at four rows a simdgroup (2 rows:
    /// 1.63 -> 0.78), a verify pass 34.5 -> 30.6 ms, speedup 1.26 -> 1.32x
    /// (two rows a simdgroup 1.335x, the same within noise).
    static let stepRowsDefault = rowsSetting("EMONE_GDN_STEP_ROWS", default: 4)
    /// Value rows a simdgroup carries in plain decode's recurrence: 1 =
    /// `gdn_delta_step_decode`, 2 or 4 = `gdn_delta_step_rows` over one token,
    /// whose arithmetic is decode's operation for operation, so the output
    /// and state are its bits (`GDNRowsKernelTests`); tests set it.
    var decodeRowsPerSimd = GDN.decodeRowsDefault
    /// `EMONE_GDN_DECODE_ROWS=1|2|4`; unset, 4. Measured (M1 Max, three
    /// interleaved rounds, four greedy prompts of 256 tokens, every output
    /// identical to one row): Qwen 3.6 4-bit 64.6 -> 66.1 tok/s median (+2.3%),
    /// Qwen 4 4-bit 38.8 -> 39.0 (within noise).
    static let decodeRowsDefault = rowsSetting("EMONE_GDN_DECODE_ROWS", default: 4)
    /// Value rows a simdgroup carries in prefill's sequential recurrence when
    /// it is not a verify block: a GDN without the chunked kernel, and a chunk
    /// that snapshots the state after its first token. 1 =
    /// `gdn_delta_step_prefill`, 2 or 4 = `gdn_delta_step_rows`, the same
    /// bits (`GDNRowsKernelTests`); tests set it.
    var prefillRowsPerSimd = GDN.prefillRowsDefault
    /// `EMONE_GDN_PREFILL_ROWS=1|2|4`; unset, 4. Measured (M1 Max, three
    /// interleaved rounds, a 7,899-token prompt, the same first token): Qwen
    /// 3.5 0.8B 8-bit, which has no chunked kernel, 57.7 -> 52.2 s median
    /// (-9.5%); Qwen 3.6 4-bit forced sequential 13.2 -> 10.8 s, against 10.5 s
    /// on its chunked kernel, so the chunked rows keep the chunked kernel.
    static let prefillRowsDefault = rowsSetting("EMONE_GDN_PREFILL_ROWS", default: 4)

    private static func rowsSetting(_ name: String, default fallback: Int) -> Int {
        ProcessInfo.processInfo.environment[name]
            .flatMap { Int($0) }.flatMap { [1, 2, 4].contains($0) ? $0 : nil } ?? fallback
    }
    /// The value rows a simdgroup actually carries when `rows` are asked
    /// for: `rows` when its pipeline exists and it divides `valueHeadDim / 4`,
    /// else 1.
    func rowsInUse(_ rows: Int) -> Int {
        deltaRowsPSOs[rows] != nil && config.valueHeadDim % (4 * rows) == 0 ? rows : 1
    }
    /// `rowsInUse(stepRowsPerSimd)`: a verify block's.
    var stepRowsInUse: Int { rowsInUse(stepRowsPerSimd) }
    /// The chunked (WY-form) prefill recurrence, when the shape has a
    /// variant (`keyHeadDim` 32, 64 or 128; `valueHeadDim` a multiple of 32)
    /// and the profile turns it on (`ModelProfile.prefillGDNChunked`). It sums
    /// in a different order from the sequential kernel, so a row takes it only
    /// after its surprisal A/B.
    private let deltaChunkPrefillPSO: MTLComputePipelineState?
    private let gatedNormPSO: MTLComputePipelineState
    private let inProjPSO: MTLComputePipelineState
    private let inProjSpecializedPSO: MTLComputePipelineState?

    let config: LinearAttentionConfig

    /// `specializedHiddenSize` compiles a constant-folded variant of the fused
    /// input projection for the decode shape. Measured elsewhere in this
    /// package: an unspecialized INT4 GEMV runs ~102 GB/s against ~141 GB/s
    /// specialized, so the runtime path must not be the only one available.
    init(
        context: MetalContext, config: LinearAttentionConfig,
        specializedHiddenSize: Int? = nil,
        abBF16: Bool = false,
        chunkedPrefill: Bool = false
    ) throws {
        precondition(
            config.keyHeadDim > 0 && config.keyHeadDim % 32 == 0,
            "keyHeadDim must be a positive multiple of 32")
        precondition(
            config.keyHeadDim / 32 <= 8,
            "keyHeadDim register tile exceeds the kernel's bound")
        precondition(
            config.valueHeadDim % 4 == 0,
            "valueHeadDim must be a multiple of 4")
        precondition(
            config.numVHeads % config.numKHeads == 0,
            "numVHeads must be a multiple of numKHeads")
        self.config = config
        self.convDecodePSO = try context.pipeline("gdn_conv_mix_decode")
        self.convPrefillPSO = try context.pipeline("gdn_conv_mix_prefill")
        self.convRowsPSO = try context.pipeline("gdn_conv_mix_rows")
        self.convTailUpdatePSO = try context.pipeline("gdn_conv_tail_update")
        self.convTailCheckpointPSO = try context.pipeline("gdn_conv_tail_checkpoint")
        self.convTailRowsCheckpointPSO = try context.pipeline("gdn_conv_tail_rows_checkpoint")
        self.qkNormPSO = try context.pipeline(
            "gdn_qk_norm",
            constants: [
                MetalFunctionConstant(
                    index: 95,
                    value: .uint32(Self.normThreadsPerGroup))
            ])
        self.deltaDecodePSO = try context.pipeline("gdn_delta_step_decode")
        self.deltaPrefillPSO = try context.pipeline("gdn_delta_step_prefill")
        var deltaRows: [Int: MTLComputePipelineState] = [:]
        let perLane = config.keyHeadDim / 32
        if [1, 2, 4, 8].contains(perLane) {
            for rows in [2, 4] {
                deltaRows[rows] = try context.pipeline(
                    "gdn_delta_step_rows\(rows)_npl\(perLane)")
            }
        }
        self.deltaRowsPSOs = deltaRows
        if chunkedPrefill, [32, 64, 128].contains(config.keyHeadDim),
            config.valueHeadDim % 32 == 0
        {
            self.deltaChunkPrefillPSO = try context.pipeline(
                "gdn_delta_chunk_prefill_dk\(config.keyHeadDim)")
        } else {
            self.deltaChunkPrefillPSO = nil
        }
        self.gatedNormPSO = try context.pipeline(
            "gdn_gated_norm",
            constants: [
                MetalFunctionConstant(
                    index: 95,
                    value: .uint32(Self.normThreadsPerGroup)),
                MetalFunctionConstant(
                    index: 96,
                    value: .bool(config.outputGate == .sigmoid)),
            ])
        // gdn.metal has always carried three alternates to the base kernel and
        // nothing ever selected them, so the decode path has only ever run the
        // 8-row, unstaged variant. They matter because every row re-reads the
        // whole x vector from device memory: a GDN layer is ~16,384 rows over a
        // 5 KiB x, which is ~80 MB of redundant traffic per layer against
        // 22.5 MiB of actual weights. Staging x once per threadgroup divides
        // that by the rows-per-threadgroup.
        //
        // EMONE_GDN_INPROJ picks one so the four can be measured against each
        // other; the default is the historical kernel until a winner is
        // demonstrated on this machine.
        let variant = GDNInProjVariant.environmentValue()
        self.inProjRowsPerThreadgroup = variant.rowsPerThreadgroup
        self.inProjPSO = try context.pipeline(
            variant.functionName,
            constants: [MetalFunctionConstant(index: 97, value: .bool(abBF16))],
            maxTotalThreadsPerThreadgroup: 512)
        if let n = specializedHiddenSize {
            self.inProjSpecializedPSO = try context.pipeline(
                variant.functionName,
                constants: [
                    MetalFunctionConstant(index: 90, value: .uint32(UInt32(config.qkvDim))),
                    MetalFunctionConstant(index: 91, value: .uint32(UInt32(config.valueDim))),
                    MetalFunctionConstant(index: 92, value: .uint32(UInt32(config.numVHeads))),
                    MetalFunctionConstant(index: 93, value: .uint32(UInt32(n))),
                    MetalFunctionConstant(index: 94, value: .bool(true)),
                    MetalFunctionConstant(index: 97, value: .bool(abBF16)),
                ],
                maxTotalThreadsPerThreadgroup: 512)
        } else {
            self.inProjSpecializedPSO = nil
        }
    }

    private let inProjRowsPerThreadgroup: Int

    /// Fused `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b` INT4 GEMV.
    /// One dispatch over the concatenated row space replaces four, of which two
    /// (a and b, `numVHeads` rows each) were near-empty launches. Bit-identical
    /// to the four separate GEMVs — the per-row body and its operand order are
    /// unchanged.
    func encodeInputProjections(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        qkv: TensorView, qkvOut: MTLBuffer,
        z: TensorView, zOut: MTLBuffer,
        a: TensorView, aOut: MTLBuffer,
        b: TensorView, bOut: MTLBuffer,
        hiddenSize: Int
    ) throws {
        precondition(
            hiddenSize % Quantization.groupSize == 0,
            "hiddenSize must be a multiple of \(Quantization.groupSize)")
        // The row body reads packed weights through a `ushort*`; the repacker
        // guarantees two-byte sub-tensor alignment but not four-byte.
        precondition(
            Int(qkv.offset) % 2 == 0 && Int(z.offset) % 2 == 0 && Int(a.offset) % 2 == 0
                && Int(b.offset) % 2 == 0,
            "gdn_in_proj_gemv_simd needs 2-aligned weights offsets")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(inProjSpecializedPSO ?? inProjPSO)
        for (slot, view) in [qkv, z, a, b].enumerated() {
            encoder.setBuffer(view.buffer, offset: Int(view.offset), index: slot * 3)
            encoder.setBuffer(view.buffer, offset: Int(view.scaleOffset), index: slot * 3 + 1)
            encoder.setBuffer(view.buffer, offset: Int(view.biasOffset), index: slot * 3 + 2)
        }
        encoder.setBuffer(x, offset: xOffset, index: 12)
        encoder.setBuffer(qkvOut, offset: 0, index: 13)
        encoder.setBuffer(zOut, offset: 0, index: 14)
        encoder.setBuffer(aOut, offset: 0, index: 15)
        encoder.setBuffer(bOut, offset: 0, index: 16)
        var qkvRows = UInt32(config.qkvDim)
        var zRows = UInt32(config.valueDim)
        var abRows = UInt32(config.numVHeads)
        var n = UInt32(hiddenSize)
        encoder.setBytes(&qkvRows, length: MemoryLayout<UInt32>.size, index: 17)
        encoder.setBytes(&zRows, length: MemoryLayout<UInt32>.size, index: 18)
        encoder.setBytes(&abRows, length: MemoryLayout<UInt32>.size, index: 19)
        encoder.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 20)
        let totalRows = config.qkvDim + config.valueDim + 2 * config.numVHeads
        // One simdgroup per row, so threads = 32 * rowsPerThreadgroup.
        let rpt = inProjRowsPerThreadgroup
        encoder.dispatchThreadgroups(
            MTLSize(width: (totalRows + rpt - 1) / rpt, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * rpt, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Decode: conv over [tail | current row] with SiLU, shifting the tail in
    /// place. `convWeight` is the BF16 `[convDim, kernel]` tensor view region.
    /// `tailOffset` selects a slot's region in a multi-sequence tail buffer.
    func encodeConvDecode(
        commandBuffer: MTLCommandBuffer,
        tail: MTLBuffer, tailOffset: Int = 0,
        qkv: MTLBuffer, qkvOffset: Int = 0,
        convWeight: MTLBuffer, convWeightOffset: Int,
        out: MTLBuffer, outOffset: Int = 0
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(convDecodePSO)
        encoder.setBuffer(tail, offset: tailOffset, index: 0)
        encoder.setBuffer(qkv, offset: qkvOffset, index: 1)
        encoder.setBuffer(convWeight, offset: convWeightOffset, index: 2)
        encoder.setBuffer(out, offset: outOffset, index: 3)
        var channels = UInt32(config.qkvDim)
        var taps = UInt32(config.convKernelSize)
        encoder.setBytes(&channels, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&taps, length: MemoryLayout<UInt32>.size, index: 5)
        dispatch1D(encoder, pipeline: convDecodePSO, threads: config.qkvDim)
        encoder.releaseEncoder()
    }

    /// Prefill: conv over [tail | chunk rows]; the tail is read-only here.
    /// `decodeOrder` sums each row's taps as `encodeConvDecode` does, so row t
    /// is the bits decode writes for that token (`gdn_conv_mix_rows`).
    func encodeConvPrefill(
        commandBuffer: MTLCommandBuffer,
        tail: MTLBuffer, tailOffset: Int = 0,
        qkvRows: MTLBuffer, qkvRowsOffset: Int = 0,
        convWeight: MTLBuffer, convWeightOffset: Int,
        out: MTLBuffer, outOffset: Int = 0,
        rows: Int,
        decodeOrder: Bool = false
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let pipeline = decodeOrder ? convRowsPSO : convPrefillPSO
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(tail, offset: tailOffset, index: 0)
        encoder.setBuffer(qkvRows, offset: qkvRowsOffset, index: 1)
        encoder.setBuffer(convWeight, offset: convWeightOffset, index: 2)
        encoder.setBuffer(out, offset: outOffset, index: 3)
        var channels = UInt32(config.qkvDim)
        var taps = UInt32(config.convKernelSize)
        var rowCount = UInt32(rows)
        encoder.setBytes(&channels, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&taps, length: MemoryLayout<UInt32>.size, index: 5)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 6)
        dispatch2D(
            encoder, pipeline: pipeline,
            width: config.qkvDim, height: rows)
        encoder.releaseEncoder()
    }

    /// After a prefill chunk: tail := last (kernel-1) raw rows of [tail | chunk].
    func encodeConvTailUpdate(
        commandBuffer: MTLCommandBuffer,
        tail: MTLBuffer, tailOffset: Int = 0,
        qkvRows: MTLBuffer, qkvRowsOffset: Int = 0,
        rows: Int
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(convTailUpdatePSO)
        encoder.setBuffer(tail, offset: tailOffset, index: 0)
        encoder.setBuffer(qkvRows, offset: qkvRowsOffset, index: 1)
        var channels = UInt32(config.qkvDim)
        var taps = UInt32(config.convKernelSize)
        var rowCount = UInt32(rows)
        encoder.setBytes(&channels, length: MemoryLayout<UInt32>.size, index: 2)
        encoder.setBytes(&taps, length: MemoryLayout<UInt32>.size, index: 3)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 4)
        dispatch2D(
            encoder, pipeline: convTailUpdatePSO,
            width: config.qkvDim, height: config.convKernelSize - 1)
        encoder.releaseEncoder()
    }

    /// Capture the conv tail after the first (confirmed) row while the normal
    /// two-row update continues to the speculative final state.
    func encodeConvTailCheckpoint(
        commandBuffer: MTLCommandBuffer,
        tail: MTLBuffer, tailOffset: Int = 0,
        qkvRows: MTLBuffer,
        checkpoint: MTLBuffer, checkpointOffset: Int = 0
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(convTailCheckpointPSO)
        encoder.setBuffer(tail, offset: tailOffset, index: 0)
        encoder.setBuffer(qkvRows, offset: 0, index: 1)
        encoder.setBuffer(checkpoint, offset: checkpointOffset, index: 2)
        var channels = UInt32(config.qkvDim)
        var taps = UInt32(config.convKernelSize)
        encoder.setBytes(&channels, length: MemoryLayout<UInt32>.size, index: 3)
        encoder.setBytes(&taps, length: MemoryLayout<UInt32>.size, index: 4)
        dispatch1D(
            encoder, pipeline: convTailCheckpointPSO,
            threads: (config.convKernelSize - 1) * config.qkvDim)
        encoder.releaseEncoder()
    }

    /// The conv tail after each of the first `rows` rows of `qkvRows`, row r
    /// at `checkpoint + r * (convKernelSize - 1) * qkvDim` halves. Encode it
    /// before `encodeConvTailUpdate`, which rewrites the tail it reads.
    func encodeConvTailRowsCheckpoint(
        commandBuffer: MTLCommandBuffer,
        tail: MTLBuffer, tailOffset: Int = 0,
        qkvRows: MTLBuffer,
        checkpoint: MTLBuffer, checkpointOffset: Int = 0,
        rows: Int
    ) throws {
        guard rows > 0 else { return }
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(convTailRowsCheckpointPSO)
        encoder.setBuffer(tail, offset: tailOffset, index: 0)
        encoder.setBuffer(qkvRows, offset: 0, index: 1)
        encoder.setBuffer(checkpoint, offset: checkpointOffset, index: 2)
        var channels = UInt32(config.qkvDim)
        var taps = UInt32(config.convKernelSize)
        var rowCount = UInt32(rows)
        encoder.setBytes(&channels, length: MemoryLayout<UInt32>.size, index: 3)
        encoder.setBytes(&taps, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 5)
        let width = 256
        encoder.dispatchThreadgroups(
            MTLSize(
                width: (config.qkvDim + width - 1) / width,
                height: config.convKernelSize - 1, depth: rows),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Per-head no-weight RMS norm over the q and k slices of `convOut`,
    /// in place, with the delta-rule scales folded in. `rows` > 1 for prefill.
    func encodeQKNorm(
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer, convOutOffset: Int = 0,
        rows: Int = 1
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(qkNormPSO)
        encoder.setBuffer(convOut, offset: convOutOffset, index: 0)
        var kHeads = UInt32(config.numKHeads)
        var keyDim = UInt32(config.keyHeadDim)
        var rowStride = UInt32(config.qkvDim)
        encoder.setBytes(&kHeads, length: MemoryLayout<UInt32>.size, index: 1)
        encoder.setBytes(&keyDim, length: MemoryLayout<UInt32>.size, index: 2)
        encoder.setBytes(&rowStride, length: MemoryLayout<UInt32>.size, index: 3)
        // K18: dispatch exactly normThreadsPerGroup threads — the kernel's
        // partial-count loop is bound to the same function constant.
        encoder.dispatchThreadgroups(
            MTLSize(width: 2 * config.numKHeads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: Int(Self.normThreadsPerGroup),
                height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    /// Decode: one gated delta rule step. `state` is FP32 [Hv, Dv, Dk],
    /// updated in place; `y` receives [Hv * Dv] FP16. `stateOffset` selects a
    /// slot's region in a multi-sequence state buffer.
    func encodeDeltaStepDecode(
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer, convOutOffset: Int = 0,
        aProj: MTLBuffer, aProjOffset: Int = 0,
        bProj: MTLBuffer, bProjOffset: Int = 0,
        aLog: MTLBuffer, aLogOffset: Int,
        dtBias: MTLBuffer, dtBiasOffset: Int,
        state: MTLBuffer, stateOffset: Int = 0,
        y: MTLBuffer, yOffset: Int = 0
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        // `gdn_delta_step_rows` over one token when decode carries several
        // value rows a simdgroup: decode's arithmetic, a quarter of the waves.
        let rowsPerSimd = rowsInUse(decodeRowsPerSimd)
        encoder.setComputePipelineState(
            rowsPerSimd > 1 ? deltaRowsPSOs[rowsPerSimd] ?? deltaDecodePSO : deltaDecodePSO)
        encoder.setBuffer(convOut, offset: convOutOffset, index: 0)
        encoder.setBuffer(aProj, offset: aProjOffset, index: 1)
        encoder.setBuffer(bProj, offset: bProjOffset, index: 2)
        encoder.setBuffer(aLog, offset: aLogOffset, index: 3)
        encoder.setBuffer(dtBias, offset: dtBiasOffset, index: 4)
        encoder.setBuffer(state, offset: stateOffset, index: 5)
        encoder.setBuffer(y, offset: yOffset, index: 6)
        setHeadDims(encoder, startingAt: 7)
        if rowsPerSimd > 1 {
            setSequentialArguments(
                encoder, rows: 1, state: state, stateOffset: stateOffset,
                checkpointState: nil, checkpointStateOffset: 0, checkpointRows: 1)
        }
        encoder.dispatchThreadgroups(
            MTLSize(
                width: config.numVHeads,
                height: config.valueHeadDim / (4 * rowsPerSimd),
                depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        encoder.releaseEncoder()
    }

    /// Buffers 11 ... 16 of the sequential recurrence kernels
    /// (`gdn_delta_step_prefill`, `gdn_delta_step_rows`): the row count and
    /// stride, and the checkpoint after rows 0 ..< `checkpointRows`, each a
    /// whole [Hv, Dv, Dk] state apart, when `checkpointState` is given.
    private func setSequentialArguments(
        _ encoder: MTLComputeCommandEncoder, rows: Int,
        state: MTLBuffer, stateOffset: Int,
        checkpointState: MTLBuffer?, checkpointStateOffset: Int, checkpointRows: Int
    ) {
        var rowCount = UInt32(rows)
        var rowStride = UInt32(config.qkvDim)
        encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 11)
        encoder.setBytes(&rowStride, length: MemoryLayout<UInt32>.size, index: 12)
        // The disabled-checkpoint path binds `state` again, so it must use the
        // same slot offset; binding offset 0 there would read another slot.
        if let checkpointState {
            encoder.setBuffer(checkpointState, offset: checkpointStateOffset, index: 13)
        } else {
            encoder.setBuffer(state, offset: stateOffset, index: 13)
        }
        var checkpointEnabled = checkpointState != nil
        encoder.setBytes(&checkpointEnabled, length: MemoryLayout<Bool>.size, index: 14)
        var checkpointRowCount = UInt32(checkpointState == nil ? 0 : checkpointRows)
        var checkpointStride = UInt32(
            config.numVHeads * config.valueHeadDim * config.keyHeadDim)
        encoder.setBytes(&checkpointRowCount, length: MemoryLayout<UInt32>.size, index: 15)
        encoder.setBytes(&checkpointStride, length: MemoryLayout<UInt32>.size, index: 16)
    }

    /// Prefill: the recurrence runs over `rows` inside the kernel; state
    /// persists in registers and is written back once. Sequential per token,
    /// or in 8-token chunks when the chunked kernel is on and no first-row
    /// checkpoint is asked for.
    func encodeDeltaStepPrefill(
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer, convOutOffset: Int = 0,
        aProj: MTLBuffer, aProjOffset: Int = 0,
        bProj: MTLBuffer, bProjOffset: Int = 0,
        aLog: MTLBuffer, aLogOffset: Int,
        dtBias: MTLBuffer, dtBiasOffset: Int,
        state: MTLBuffer, stateOffset: Int = 0,
        checkpointState: MTLBuffer? = nil,
        checkpointStateOffset: Int = 0,
        checkpointRows: Int = 1,
        y: MTLBuffer, yOffset: Int = 0,
        rows: Int,
        stepwise: Bool = false
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        // `stepwise` keeps the sequential recurrence, whose per-token math is
        // `gdn_delta_step_decode`'s, where the chunked form would be taken.
        if !stepwise, let chunkPSO = deltaChunkPrefillPSO, checkpointState == nil {
            encoder.setComputePipelineState(chunkPSO)
            encoder.setBuffer(convOut, offset: convOutOffset, index: 0)
            encoder.setBuffer(aProj, offset: aProjOffset, index: 1)
            encoder.setBuffer(bProj, offset: bProjOffset, index: 2)
            encoder.setBuffer(aLog, offset: aLogOffset, index: 3)
            encoder.setBuffer(dtBias, offset: dtBiasOffset, index: 4)
            encoder.setBuffer(state, offset: stateOffset, index: 5)
            encoder.setBuffer(y, offset: yOffset, index: 6)
            setHeadDims(encoder, startingAt: 7)
            var rowCount = UInt32(rows)
            var rowStride = UInt32(config.qkvDim)
            encoder.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 11)
            encoder.setBytes(&rowStride, length: MemoryLayout<UInt32>.size, index: 12)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: config.valueHeadDim / 32, depth: config.numVHeads),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            encoder.releaseEncoder()
            return
        }
        let rowsPerSimd = rowsInUse(stepwise ? stepRowsPerSimd : prefillRowsPerSimd)
        encoder.setComputePipelineState(deltaRowsPSOs[rowsPerSimd] ?? deltaPrefillPSO)
        encoder.setBuffer(convOut, offset: convOutOffset, index: 0)
        encoder.setBuffer(aProj, offset: aProjOffset, index: 1)
        encoder.setBuffer(bProj, offset: bProjOffset, index: 2)
        encoder.setBuffer(aLog, offset: aLogOffset, index: 3)
        encoder.setBuffer(dtBias, offset: dtBiasOffset, index: 4)
        encoder.setBuffer(state, offset: stateOffset, index: 5)
        encoder.setBuffer(y, offset: yOffset, index: 6)
        setHeadDims(encoder, startingAt: 7)
        // The MTP pair keeps only row 0's state; a verify block all but the last.
        setSequentialArguments(
            encoder, rows: rows, state: state, stateOffset: stateOffset,
            checkpointState: checkpointState, checkpointStateOffset: checkpointStateOffset,
            checkpointRows: checkpointRows)
        encoder.dispatchThreadgroups(
            MTLSize(
                width: config.numVHeads,
                height: config.valueHeadDim / (4 * rowsPerSimd),
                depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        encoder.releaseEncoder()
    }

    /// out = rmsnorm(y; weight) * silu(z), per value head, `rows` rows.
    func encodeGatedNorm(
        commandBuffer: MTLCommandBuffer,
        y: MTLBuffer, yOffset: Int = 0,
        z: MTLBuffer, zOffset: Int = 0,
        weight: MTLBuffer, weightOffset: Int,
        out: MTLBuffer, outOffset: Int = 0,
        rows: Int = 1
    ) throws {
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(gatedNormPSO)
        encoder.setBuffer(y, offset: yOffset, index: 0)
        encoder.setBuffer(z, offset: zOffset, index: 1)
        encoder.setBuffer(weight, offset: weightOffset, index: 2)
        encoder.setBuffer(out, offset: outOffset, index: 3)
        var vHeads = UInt32(config.numVHeads)
        var valueDim = UInt32(config.valueHeadDim)
        encoder.setBytes(&vHeads, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&valueDim, length: MemoryLayout<UInt32>.size, index: 5)
        // K18: dispatch exactly normThreadsPerGroup threads — the kernel's
        // partial-count loop is bound to the same function constant.
        encoder.dispatchThreadgroups(
            MTLSize(width: config.numVHeads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: Int(Self.normThreadsPerGroup),
                height: 1, depth: 1))
        encoder.releaseEncoder()
    }

    private func setHeadDims(_ encoder: MTLComputeCommandEncoder, startingAt index: Int) {
        var kHeads = UInt32(config.numKHeads)
        var vHeads = UInt32(config.numVHeads)
        var keyDim = UInt32(config.keyHeadDim)
        var valueDim = UInt32(config.valueHeadDim)
        encoder.setBytes(&kHeads, length: MemoryLayout<UInt32>.size, index: index)
        encoder.setBytes(&vHeads, length: MemoryLayout<UInt32>.size, index: index + 1)
        encoder.setBytes(&keyDim, length: MemoryLayout<UInt32>.size, index: index + 2)
        encoder.setBytes(&valueDim, length: MemoryLayout<UInt32>.size, index: index + 3)
    }

    private func dispatch1D(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        threads: Int
    ) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    private func dispatch2D(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int, height: Int
    ) {
        let tgWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }
}

/// Which `gdn_in_proj` kernel decode runs. The alternates differ in rows per
/// threadgroup and in whether `x` is staged in threadgroup memory before the
/// row bodies read it; all four compute the same result.
enum GDNInProjVariant: String {
    case base, xsh8, r16, xsh16

    var functionName: String {
        switch self {
        case .base: return "gdn_in_proj_gemv_simd"
        case .xsh8: return "gdn_in_proj_gemv_simd_xsh8"
        case .r16: return "gdn_in_proj_gemv_simd_r16"
        case .xsh16: return "gdn_in_proj_gemv_simd_xsh16"
        }
    }

    var rowsPerThreadgroup: Int {
        switch self {
        case .base, .xsh8: return 8
        case .r16, .xsh16: return 16
        }
    }

    static func environmentValue(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> GDNInProjVariant {
        environment["EMONE_GDN_INPROJ"].flatMap(GDNInProjVariant.init(rawValue:)) ?? .base
    }
}
