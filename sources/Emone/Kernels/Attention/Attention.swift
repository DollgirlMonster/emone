import Foundation
import Metal

struct AttentionSplitGeometry: Sendable, Equatable {
    let effectiveLength: Int
    let numChunks: Int
    let chunkLength: Int
    let partialThreadgroups: Int
    let useSWAGroupedPartial: Bool
}

/// Swift wrapper for sliding-window and full-causal decode attention.
///
/// The kernels assume a single decoded query token (`M_q = 1`) and a
/// contiguous KV cache of length `seqLen`. The MPP-tensor-core prefill path
/// (`M_q > 1`) is separate.
///
/// Buffer contracts (FP16 throughout):
///   - `q`   : `[numQHeads, headDim]`
///   - `k`   : `[seqLen, numKVHeads, headDim]`
///   - `v`   : same shape as `k`. Full-layer K and V must remain distinct after
///             their separate per-head normalization and RoPE paths.
///   - `out` : `[numQHeads, headDim]`
final class Attention {
    private let ctx: MetalContext
    private let psoPartial: MTLComputePipelineState
    private let psoGQAPartial: MTLComputePipelineState
    private let psoCombine: MTLComputePipelineState
    private let psoPartialSWA: MTLComputePipelineState
    private let psoPartialFull: MTLComputePipelineState
    private let psoGQAPartialSWA: MTLComputePipelineState
    private let psoGQAPartialSWAChunks16: MTLComputePipelineState
    private let psoPartialFullChunks16: MTLComputePipelineState
    private let psoCombineSWA: MTLComputePipelineState
    private let psoCombineFull: MTLComputePipelineState
    private let psoCombineSWAChunks16: MTLComputePipelineState
    private let psoCombineFullChunks16: MTLComputePipelineState

    /// Mirrors `kAttnThreads` in `attention.metal`. The kernel was authored
    /// with a hardcoded 256-thread group so its threadgroup-memory scratch
    /// (q_smem[512] + reduce[8] + bcast) sizes are correct.
    static let threadsPerGroup: Int = 256

    // 32: Qwen3.8-Flash-Next has 24 query heads against Qwen 3.6's 16. This
    // only sizes the split-KV reduction scratch (maxQHeads x maxChunks, and
    // the same again x maxHeadDim), so the cost is ~2 MB of host-side buffer,
    // and the kernels read the real head count from their arguments.
    /// Project ceilings for the split-KV partial scratch. `kAttnMaxHeadDim` in
    /// attention.metal is 512; the model has 16 Q heads; `maxChunks` bounds the
    /// split factor (and therefore the scratch size: 16·64·512 FP32 ≈ 2 MB).
    static let maxQHeads = 32
    static let maxHeadDim = 512
    static let maxChunks = 64
    /// Full attention uses 16 base chunks by default.
    private static let defaultFullChunks = 16
    private static let defaultGQASWAChunks = 8

    // Partial state written by pass 1, read by pass 2. One shared allocation:
    // attention runs once per layer, serially, and pass 2 hazard-tracks pass 1
    // within the same command buffer — no race (mirrors MoE.routerLogits).
    private let mPartial: MTLBuffer
    private let dPartial: MTLBuffer
    private let oPartial: MTLBuffer

    init(context: MetalContext) throws {
        self.ctx = context
        self.psoPartial = try context.pipeline("attention_decode_partial")
        self.psoGQAPartial = try context.pipeline("attention_decode_gqa_swa_partial")
        self.psoCombine = try context.pipeline("attention_decode_combine")
        self.psoPartialSWA = try Self.specializedPipeline(
            context,
            "attention_decode_partial",
            headDim: 256,
            numQHeads: 16,
            numKVHeads: 8)
        self.psoPartialFull = try Self.specializedPipeline(
            context,
            "attention_decode_partial",
            headDim: 512,
            numQHeads: 16,
            numKVHeads: 2)
        self.psoGQAPartialSWA = try Self.specializedPipeline(
            context,
            "attention_decode_gqa_swa_partial",
            headDim: 256,
            numQHeads: 16,
            numKVHeads: 8)
        self.psoGQAPartialSWAChunks16 = try Self.specializedPipeline(
            context,
            "attention_decode_gqa_swa_partial",
            headDim: 256,
            numQHeads: 16,
            numKVHeads: 8,
            numChunks: 16)
        self.psoPartialFullChunks16 = try Self.specializedPipeline(
            context,
            "attention_decode_partial",
            headDim: 512,
            numQHeads: 16,
            numKVHeads: 2,
            numChunks: 16)
        self.psoCombineSWA = try Self.specializedPipeline(
            context,
            "attention_decode_combine",
            headDim: 256,
            numQHeads: 16,
            numKVHeads: 8)
        self.psoCombineFull = try Self.specializedPipeline(
            context,
            "attention_decode_combine",
            headDim: 512,
            numQHeads: 16,
            numKVHeads: 2)
        self.psoCombineSWAChunks16 = try Self.specializedPipeline(
            context,
            "attention_decode_combine",
            headDim: 256,
            numQHeads: 16,
            numKVHeads: 8,
            numChunks: 16)
        self.psoCombineFullChunks16 = try Self.specializedPipeline(
            context,
            "attention_decode_combine",
            headDim: 512,
            numQHeads: 16,
            numKVHeads: 2,
            numChunks: 16)
        let md = Self.maxQHeads * Self.maxChunks
        guard
            let m = context.device.makeBuffer(
                length: md * MemoryLayout<Float>.size,
                options: .storageModeShared),
            let d = context.device.makeBuffer(
                length: md * MemoryLayout<Float>.size,
                options: .storageModeShared),
            let o = context.device.makeBuffer(
                length: md * Self.maxHeadDim * MemoryLayout<Float>.size,
                options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("attention split-KV scratch")
        }
        self.mPartial = m
        self.dPartial = d
        self.oPartial = o
        self.splitStateLock = NSLock()
        // A `uint` placeholder, not a byte: the decode kernels bind this where
        // they declare `device const uint*`, which is what the prefill side's
        // comment explains at length.
        guard
            let empty = context.device.makeBuffer(
                length: MemoryLayout<UInt32>.size, options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("attention keep-mask placeholder")
        }
        empty.contents().bindMemory(to: UInt32.self, capacity: 1).pointee = 0
        empty.label = "attention.keepMask.unused"
        self.emptyKeepMask = empty
        self.splitInFlight = false
    }

    // K15: the split-KV partial scratch (mPartial/dPartial/oPartial) is shared
    // instance state written by pass 1 and read by pass 2. The runtime encodes
    // attention strictly serially — one layer at a time, one command buffer —
    // so no two encodeSplit calls may be in flight. Guard that contract at
    // runtime: a reentrant encodeSplit would corrupt pass-1 state and is a
    // programming error, so it throws loudly instead of silently corrupting.
    private let splitStateLock: NSLock
    /// Simdgroup-per-key pass 1 (attention_decode_partial_simd), used when a
    /// sparse selection is in play. Built per (head_dim, heads, chunks) on
    /// first use. EMONE_ATTN_SIMD_PARTIAL=0 keeps the serial kernel.
    private var simdPartialCache: [String: MTLComputePipelineState] = [:]
    /// Test hook: forces the simd (true) or serial (false) pass 1.
    var simdPartialOverride: Bool?
    private static let simdPartialDefault =
        ProcessInfo.processInfo.environment["EMONE_ATTN_SIMD_PARTIAL"] != "0"
    private var simdPartialEnabled: Bool { simdPartialOverride ?? Self.simdPartialDefault }
    private func simdPartialPipeline(
        headDim: UInt32, numQHeads: UInt32,
        numKVHeads: UInt32, numChunks: Int
    ) -> MTLComputePipelineState? {
        let key = "\(headDim)/\(numQHeads)/\(numKVHeads)/\(numChunks)"
        if let pso = simdPartialCache[key] { return pso }
        let specializedChunks = numChunks == 16 ? Optional(UInt32(numChunks)) : nil
        guard
            let pso = try? Self.specializedPipeline(
                ctx, "attention_decode_partial_simd",
                headDim: headDim, numQHeads: numQHeads,
                numKVHeads: numKVHeads,
                numChunks: specializedChunks)
        else { return nil }
        simdPartialCache[key] = pso
        return pso
    }
    /// One byte, bound whenever no selection is in play: Metal requires the
    /// argument, and `use_keep` is what actually turns the mask off.
    private let emptyKeepMask: MTLBuffer
    private var splitInFlight: Bool
    /// Verify-block partials (`encodeFullRows`), [rows, heads, chunks] and the
    /// same again x head_dim, grown on first use to the largest block seen.
    private var rowsScratch: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer, units: Int)?
    private var rowsPipelines: [String: MTLComputePipelineState] = [:]

    /// Number of K/V chunks for a range of `effLen` positions — the split
    /// factor used by the production split path.
    static func chunkCount(effLen: Int, preferGQASWA: Bool = false) -> Int {
        let eff = max(1, effLen)
        let defaultChunks = preferGQASWA ? defaultGQASWAChunks : defaultFullChunks
        return max(1, min(defaultChunks, min(maxChunks, eff)))
    }

    /// `EMONE_ATTN_DECODE_LONG=1`: dense full attention past
    /// `longDecodeMinKeys` takes the simdgroup pass 1 and one chunk per
    /// `longDecodeChunkKeys` keys (up to `maxChunks`) instead of a fixed 16.
    /// The serial pass 1 costs ~10 us per key per threadgroup, so at a fixed 16
    /// chunks decode slows linearly with context: Qwen 3.6 35B-A3B 4-bit on an
    /// M1 Max fell from ~23 tok/s near empty to ~3 tok/s at 95K. Off by default
    /// until a surprisal A/B clears it: the simd kernel sums keys in another
    /// order.
    static let longDecodeEnabled =
        ProcessInfo.processInfo.environment["EMONE_ATTN_DECODE_LONG"] == "1"
    /// Set from `ModelProfile.decodeLong` by the runner, which has already
    /// applied the environment; nil (tests, other callers) reads it here.
    var longDecodeOverride: Bool?
    private var longDecodeOn: Bool { longDecodeOverride ?? Self.longDecodeEnabled }
    static let longDecodeMinKeys = 4_096
    static let longDecodeChunkKeys = 1_024

    /// `EMONE_ATTN_DECODE_SIMD=1`: dense full attention takes the simdgroup
    /// pass 1 at every length, not only past `longDecodeMinKeys` or under a
    /// selection, with the same chunks. The serial pass 1 spends a two-barrier
    /// block reduction on every key; at 1k keys it is ~1.4 ms of each verify
    /// row on Qwen 3.6 (M1 Max). The verify block follows decode
    /// (`attention_decode_partial_simd_rows`). Off by default: it sums keys in
    /// another order than the serial pass 1, so decode's bits move.
    static let decodeSimdEnabled =
        ProcessInfo.processInfo.environment["EMONE_ATTN_DECODE_SIMD"] == "1"
    /// Set from `ModelProfile.decodeSimd` by the runner; nil reads the
    /// environment here.
    var decodeSimdOverride: Bool?
    private var decodeSimdOn: Bool { decodeSimdOverride ?? Self.decodeSimdEnabled }

    static func splitGeometry(
        numQHeads: UInt32,
        numKVHeads: UInt32,
        seqLen: UInt32,
        kvStart: UInt32,
        preferGQASWA: Bool,
        longDecode: Bool = false
    ) -> AttentionSplitGeometry {
        let qPerKV = Int(numQHeads / numKVHeads)
        let useSWAGQAPartial = preferGQASWA && qPerKV <= 2
        let effectiveLength = Int(seqLen) - Int(kvStart)
        var baseChunks = Self.chunkCount(
            effLen: effectiveLength,
            preferGQASWA: useSWAGQAPartial)
        if longDecode, !useSWAGQAPartial, effectiveLength >= Self.longDecodeMinKeys {
            let byLength =
                (effectiveLength + Self.longDecodeChunkKeys - 1) / Self.longDecodeChunkKeys
            baseChunks = max(baseChunks, min(Self.maxChunks, byLength))
        }
        let numChunks =
            useSWAGQAPartial
            ? max(baseChunks, min(Self.maxChunks, baseChunks * qPerKV))
            : baseChunks
        let chunkLength = (max(1, effectiveLength) + numChunks - 1) / numChunks
        let partialHeadGroups = useSWAGQAPartial ? Int(numKVHeads) : Int(numQHeads)
        return AttentionSplitGeometry(
            effectiveLength: effectiveLength,
            numChunks: numChunks,
            chunkLength: chunkLength,
            partialThreadgroups: partialHeadGroups * numChunks,
            useSWAGroupedPartial: useSWAGQAPartial)
    }

    /// Sliding-window attention. `window` caps the K/V positions to the most
    /// recent `window` entries (`[max(0, seqLen-window), seqLen)`).
    /// `scale` defaults to `rsqrt(head_dim)` for generic callers;
    /// callers with a configured attention scale pass it explicitly.
    func encodeSWA(
        commandBuffer: MTLCommandBuffer,
        q: MTLBuffer, qOffset: Int = 0,
        k: MTLBuffer, kOffset: Int = 0,
        v: MTLBuffer, vOffset: Int = 0,
        out: MTLBuffer, outOffset: Int = 0,
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        seqLen: UInt32,
        window: UInt32,
        scale: Float? = nil,
        ringCapacity: UInt32 = 0,
        kvFormat: KVView? = nil
    ) throws {
        precondition(
            numQHeads % numKVHeads == 0,
            "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(
            headDim <= 512,
            "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        let sc = scale ?? Self.defaultScale(headDim: headDim)
        let kvStart = seqLen > window ? seqLen - window : 0

        try encodeSplit(
            commandBuffer: commandBuffer,
            q: q, qOffset: qOffset, k: k, kOffset: kOffset,
            v: v, vOffset: vOffset, out: out, outOffset: outOffset,
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
            seqLen: seqLen, kvStart: kvStart, scale: sc,
            preferGQASWA: true,
            ringCapacity: ringCapacity,
            kvFormat: kvFormat)
    }

    /// Full attention. Separate normalization and RoPE make the cache streams
    /// distinct here. `scale` mirrors `encodeSWA`.
    func encodeFull(
        commandBuffer: MTLCommandBuffer,
        q: MTLBuffer, qOffset: Int = 0,
        k: MTLBuffer, kOffset: Int = 0,
        v: MTLBuffer, vOffset: Int = 0,
        out: MTLBuffer, outOffset: Int = 0,
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        seqLen: UInt32,
        scale: Float? = nil,
        kvFormat: KVView? = nil,
        keepMask: MTLBuffer? = nil
    ) throws {
        precondition(
            numQHeads % numKVHeads == 0,
            "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(
            headDim <= 512,
            "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        precondition(seqLen > 0, "full attention requires at least one KV position")
        let sc = scale ?? Self.defaultScale(headDim: headDim)

        try encodeSplit(
            commandBuffer: commandBuffer,
            q: q, qOffset: qOffset, k: k, kOffset: kOffset,
            v: v, vOffset: vOffset, out: out, outOffset: outOffset,
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
            seqLen: seqLen, kvStart: 0, scale: sc,
            preferGQASWA: false,
            kvFormat: kvFormat,
            keepMask: keepMask)
    }

    /// Largest verify block `encodeFullRows` takes; bounds its geometry table.
    static let maxBlockRows = 64

    /// Full attention over a verify block (`EMONE_VERIFY_ROWS`): `rows`
    /// consecutive decode tokens, queries `qRowStrideElements` apart, row r
    /// attending to keys `[0, firstSeqLen + r)`. Every row gets the bits
    /// `encodeFull` writes for that token, with that token's own split
    /// geometry and pass 1, from one pass-1 and one pass-2 dispatch for the
    /// whole block (`attention_decode_partial_rows` for the serial pass 1,
    /// `attention_decode_partial_simd_rows` for the simdgroup one).
    ///
    /// Returns false, having encoded nothing, where decode's pass 1 is one this
    /// does not reproduce -- rows on both sides of a pass-1 switch, a serial
    /// pass-1 threadgroup narrower than 256, a simdgroup one of another width
    /// than this kernel's -- or the shape is out of range. The caller then
    /// runs `encodeFull` per row, which is exact by definition.
    func encodeFullRows(
        commandBuffer: MTLCommandBuffer,
        q: MTLBuffer, qOffset: Int = 0, qRowStrideElements: Int,
        k: MTLBuffer, kOffset: Int = 0,
        v: MTLBuffer, vOffset: Int = 0,
        out: MTLBuffer, outOffset: Int = 0, outRowStrideElements: Int,
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        firstSeqLen: UInt32,
        rows: Int,
        scale: Float? = nil,
        kvFormat: KVView? = nil
    ) throws -> Bool {
        guard rows >= 1, rows <= Self.maxBlockRows, firstSeqLen > 0,
            headDim > 0, headDim % 32 == 0, Int(headDim) <= Self.maxHeadDim,
            numKVHeads > 0, numQHeads % numKVHeads == 0,
            Int(numQHeads) <= Self.maxQHeads
        else { return false }
        guard
            let plan = verifyRowsGeometry(
                headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                firstSeqLen: firstSeqLen, rows: rows)
        else { return false }
        let geometry = plan.geometry
        let ncMax = geometry.map { Int($0.z) }.max() ?? 1
        let units = rows * Int(numQHeads) * ncMax
        let partialPSO = try verifyRowsPipeline(
            plan.simdWidth == nil
                ? "attention_decode_partial_rows" : "attention_decode_partial_simd_rows",
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads)
        // The simdgroup pass 1 deals keys out by simdgroup count, so its
        // threadgroups must be as wide as decode's.
        if let width = plan.simdWidth,
            min(Self.threadsPerGroup, partialPSO.maxTotalThreadsPerThreadgroup) != width
        {
            return false
        }
        let scratch = try verifyRowsScratch(units: units, headDim: Int(headDim))

        guard let p1 = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        p1.setComputePipelineState(partialPSO)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: kOffset, index: 1)
        p1.setBuffer(v, offset: vOffset, index: 2)
        p1.setBuffer(scratch.m, offset: 0, index: 3)
        p1.setBuffer(scratch.d, offset: 0, index: 4)
        p1.setBuffer(scratch.o, offset: 0, index: 5)
        var hd = headDim
        var nq = numQHeads
        var nkv = numKVHeads
        p1.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 6)
        p1.setBytes(&nq, length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 8)
        geometry.withUnsafeBytes { raw in
            if let base = raw.baseAddress { p1.setBytes(base, length: raw.count, index: 9) }
        }
        var rowCount = UInt32(rows)
        var maxChunks = UInt32(ncMax)
        var sc = scale ?? Self.defaultScale(headDim: headDim)
        p1.setBytes(&rowCount, length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&maxChunks, length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&sc, length: MemoryLayout<Float>.size, index: 12)
        var kvBits = UInt32(kvFormat?.precision.rawValue ?? 16)
        var kvStride = UInt32(kvFormat?.stride ?? 0)
        var kvValueBytes = UInt32(kvFormat?.valueBytes ?? 0)
        var kvGroupSize = UInt32(kvFormat?.groupSize ?? KVCacheManager.quantizationGroupSize)
        p1.setBytes(&kvBits, length: MemoryLayout<UInt32>.size, index: 13)
        p1.setBytes(&kvStride, length: MemoryLayout<UInt32>.size, index: 14)
        p1.setBytes(&kvValueBytes, length: MemoryLayout<UInt32>.size, index: 15)
        p1.setBytes(&kvGroupSize, length: MemoryLayout<UInt32>.size, index: 16)
        var qStride = UInt32(qRowStrideElements)
        p1.setBytes(&qStride, length: MemoryLayout<UInt32>.size, index: 17)
        if let width = plan.simdWidth {
            // One threadgroup per (row, head, chunk).
            p1.setBuffer(emptyKeepMask, offset: 0, index: 18)
            p1.dispatchThreadgroups(
                MTLSize(width: units, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        } else {
            // One simdgroup per (row, head, chunk).
            let width = max(
                32, min(Self.threadsPerGroup, partialPSO.maxTotalThreadsPerThreadgroup) / 32 * 32)
            let unitsPerGroup = width / 32
            p1.dispatchThreadgroups(
                MTLSize(width: (units + unitsPerGroup - 1) / unitsPerGroup, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        }
        p1.releaseEncoder()

        // Pass 2 with decode's combine specialization for each row's chunk
        // count: rows that would take different pipelines go in their own
        // dispatch (at most two runs: short contexts change the count).
        var first = 0
        while first < rows {
            let key = combineChunksConstant(
                headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                numChunks: Int(geometry[first].z))
            var end = first + 1
            while end < rows,
                combineChunksConstant(
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    numChunks: Int(geometry[end].z)) == key
            {
                end += 1
            }
            try encodeVerifyRowsCombine(
                commandBuffer: commandBuffer, scratch: scratch, geometry: geometry,
                out: out, outOffset: outOffset, outRowStrideElements: outRowStrideElements,
                headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                ncMax: ncMax, rows: first..<end, specialization: key)
            first = end
        }
        return true
    }

    /// Each row's decode split geometry as (seq_len, chunk_len, num_chunks, 0),
    /// and which pass 1 decode runs for every row: the serial one
    /// (`simdWidth` nil) or the simdgroup one at that threadgroup width. Nil
    /// when the rows' pass 1 differ, or a serial one is narrower than 256.
    private func verifyRowsGeometry(
        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
        firstSeqLen: UInt32, rows: Int
    ) -> (geometry: [SIMD4<UInt32>], simdWidth: Int?)? {
        var geometry: [SIMD4<UInt32>] = []
        geometry.reserveCapacity(rows)
        var widths: Set<Int?> = []
        for row in 0..<rows {
            let seqLen = firstSeqLen + UInt32(row)
            let split = Self.splitGeometry(
                numQHeads: numQHeads, numKVHeads: numKVHeads,
                seqLen: seqLen, kvStart: 0, preferGQASWA: false,
                longDecode: longDecodeOn)
            // encodeSplit's simd pass-1 condition for a dense full layer.
            let longDense = longDecodeOn && split.effectiveLength >= Self.longDecodeMinKeys
            if longDense || decodeSimdOn, headDim <= 256, simdPartialEnabled,
                let simd = simdPartialPipeline(
                    headDim: headDim, numQHeads: numQHeads,
                    numKVHeads: numKVHeads, numChunks: split.numChunks)
            {
                widths.insert(min(Self.threadsPerGroup, simd.maxTotalThreadsPerThreadgroup))
            } else {
                let decodePass1 = partialPipeline(
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    numChunks: split.numChunks, useGQAPartial: false)
                guard
                    min(Self.threadsPerGroup, decodePass1.maxTotalThreadsPerThreadgroup)
                        == Self.threadsPerGroup
                else { return nil }
                widths.insert(nil)
            }
            geometry.append(
                SIMD4(seqLen, UInt32(split.chunkLength), UInt32(split.numChunks), 0))
        }
        guard widths.count == 1, let width = widths.first else { return nil }
        return (geometry, width)
    }

    /// The chunk-count specialization `combinePipeline` gives decode's pass 2
    /// for this shape: nil for the generic pipeline, 0 for head/shape constants
    /// only, 16 for the 16-chunk variant.
    private func combineChunksConstant(
        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32, numChunks: Int
    ) -> UInt32? {
        let specialized =
            (headDim == 256 && numQHeads == 16 && numKVHeads == 8)
            || (headDim == 512 && numQHeads == 16 && numKVHeads == 2)
        guard specialized else { return nil }
        return numChunks == 16 ? 16 : 0
    }

    private func encodeVerifyRowsCombine(
        commandBuffer: MTLCommandBuffer,
        scratch: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer, units: Int),
        geometry: [SIMD4<UInt32>],
        out: MTLBuffer, outOffset: Int, outRowStrideElements: Int,
        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
        ncMax: Int, rows: Range<Int>, specialization: UInt32?
    ) throws {
        let pso = try verifyRowsPipeline(
            "attention_decode_combine_rows",
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
            specialized: specialization != nil,
            numChunks: specialization == 16 ? 16 : nil)
        guard let p2 = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        p2.setComputePipelineState(pso)
        p2.setBuffer(scratch.m, offset: 0, index: 0)
        p2.setBuffer(scratch.d, offset: 0, index: 1)
        p2.setBuffer(scratch.o, offset: 0, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd = headDim
        p2.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 4)
        geometry.withUnsafeBytes { raw in
            if let base = raw.baseAddress { p2.setBytes(base, length: raw.count, index: 5) }
        }
        var maxChunks = UInt32(ncMax)
        var nq = numQHeads
        var outStride = UInt32(outRowStrideElements)
        var firstRow = UInt32(rows.lowerBound)
        p2.setBytes(&maxChunks, length: MemoryLayout<UInt32>.size, index: 6)
        p2.setBytes(&nq, length: MemoryLayout<UInt32>.size, index: 7)
        p2.setBytes(&outStride, length: MemoryLayout<UInt32>.size, index: 8)
        p2.setBytes(&firstRow, length: MemoryLayout<UInt32>.size, index: 9)
        let width = min(Self.threadsPerGroup, pso.maxTotalThreadsPerThreadgroup)
        p2.dispatchThreadgroups(
            MTLSize(width: Int(numQHeads), height: rows.count, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        p2.releaseEncoder()
    }

    /// `specialized` folds head_dim and the head counts as constants, as decode's
    /// specialized pipelines do; `numChunks` folds the chunk count as well.
    private func verifyRowsPipeline(
        _ name: String,
        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
        specialized: Bool = true, numChunks: UInt32? = nil
    ) throws -> MTLComputePipelineState {
        let shape = specialized ? "\(headDim)/\(numQHeads)/\(numKVHeads)" : "-"
        let key = "\(name)/\(shape)/\(numChunks.map { String($0) } ?? "-")"
        if let pso = rowsPipelines[key] { return pso }
        let pso: MTLComputePipelineState
        if specialized {
            pso = try Self.specializedPipeline(
                ctx, name, headDim: headDim, numQHeads: numQHeads,
                numKVHeads: numKVHeads, numChunks: numChunks)
        } else {
            pso = try ctx.pipeline(name)
        }
        rowsPipelines[key] = pso
        return pso
    }

    private func verifyRowsScratch(
        units: Int, headDim: Int
    ) throws -> (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer, units: Int) {
        if let scratch = rowsScratch, scratch.units >= units,
            scratch.o.length >= units * headDim * MemoryLayout<Float>.size
        {
            return scratch
        }
        guard
            let m = ctx.device.makeBuffer(
                length: units * MemoryLayout<Float>.size, options: .storageModePrivate),
            let d = ctx.device.makeBuffer(
                length: units * MemoryLayout<Float>.size, options: .storageModePrivate),
            let o = ctx.device.makeBuffer(
                length: units * headDim * MemoryLayout<Float>.size,
                options: .storageModePrivate)
        else {
            throw MetalError.bufferAllocationFailed("attention verify-rows scratch")
        }
        let scratch = (m: m, d: d, o: o, units: units)
        rowsScratch = scratch
        return scratch
    }

    /// Two-pass split-KV (Flash-Decoding) dispatch shared by SWA and full
    /// attention — they differ only by `kvStart`. Pass 1 fans the head's
    /// `[kvStart, seqLen)` range across `chunkCount` threadgroups per head;
    /// pass 2 merges the partials. Both encoders go on the same command buffer
    /// so pass 2 hazard-tracks the partial scratch written by pass 1.
    private func encodeSplit(
        commandBuffer: MTLCommandBuffer,
        q: MTLBuffer, qOffset: Int,
        k: MTLBuffer, kOffset: Int,
        v: MTLBuffer, vOffset: Int,
        out: MTLBuffer, outOffset: Int,
        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
        seqLen: UInt32, kvStart: UInt32, scale: Float,
        preferGQASWA: Bool,
        ringCapacity: UInt32 = 0,
        kvFormat: KVView? = nil,
        keepMask: MTLBuffer? = nil
    ) throws {
        precondition(
            Int(numQHeads) <= Self.maxQHeads,
            "numQHeads \(numQHeads) exceeds split-KV scratch (max \(Self.maxQHeads))")
        precondition(
            Int(headDim) <= Self.maxHeadDim,
            "head_dim \(headDim) exceeds split-KV scratch (max \(Self.maxHeadDim))")
        precondition(
            ringCapacity == 0 || preferGQASWA,
            "KV ring is only valid for SWA attention")
        // Only the full-attention kernel reads the selection. Binding it for
        // the GQA/SWA path would be silently ignored, which is the wrong kind
        // of quiet for a mask whose whole job is to change what is attended.
        precondition(
            keepMask == nil || !preferGQASWA,
            "sparse key selection is not implemented for the GQA/SWA path")
        splitStateLock.lock()
        let reentered = splitInFlight
        splitInFlight = true
        splitStateLock.unlock()
        defer {
            splitStateLock.lock()
            splitInFlight = false
            splitStateLock.unlock()
        }
        guard !reentered else {
            throw MetalError.invalidState(
                "encodeSplit re-entered while the previous split-KV pass was in flight; attention must encode serially per layer"
            )
        }
        let geometry = Self.splitGeometry(
            numQHeads: numQHeads,
            numKVHeads: numKVHeads,
            seqLen: seqLen,
            kvStart: kvStart,
            preferGQASWA: preferGQASWA,
            longDecode: longDecodeOn && keepMask == nil && ringCapacity == 0)
        let useSWAGQAPartial = geometry.useSWAGroupedPartial
        let longDense =
            longDecodeOn && keepMask == nil
            && geometry.effectiveLength >= Self.longDecodeMinKeys
        let nChunks = geometry.numChunks
        let chunkLen = geometry.chunkLength
        var partialPSO = partialPipeline(
            headDim: headDim,
            numQHeads: numQHeads,
            numKVHeads: numKVHeads,
            numChunks: nChunks,
            useGQAPartial: useSWAGQAPartial,
            ringCapacity: ringCapacity)
        if keepMask != nil || longDense || (decodeSimdOn && !preferGQASWA),
            !useSWAGQAPartial, ringCapacity == 0, headDim % 32 == 0,
            headDim <= 256,
            simdPartialEnabled,
            let simd = simdPartialPipeline(
                headDim: headDim, numQHeads: numQHeads,
                numKVHeads: numKVHeads, numChunks: nChunks)
        {
            partialPSO = simd
        }
        let tgWidth = min(Self.threadsPerGroup, Int(partialPSO.maxTotalThreadsPerThreadgroup))

        guard let p1 = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        p1.setComputePipelineState(partialPSO)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: kOffset, index: 1)
        p1.setBuffer(v, offset: vOffset, index: 2)
        p1.setBuffer(mPartial, offset: 0, index: 3)
        p1.setBuffer(dPartial, offset: 0, index: 4)
        p1.setBuffer(oPartial, offset: 0, index: 5)
        var hd = headDim
        var nq = numQHeads
        var nkv = numKVHeads
        var sl = seqLen
        var ks = kvStart
        var cl = UInt32(chunkLen)
        var nc = UInt32(nChunks)
        var sc = scale
        p1.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 6)
        p1.setBytes(&nq, length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&sl, length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&ks, length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&cl, length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&nc, length: MemoryLayout<UInt32>.size, index: 12)
        p1.setBytes(&sc, length: MemoryLayout<Float>.size, index: 13)
        var kvBits = UInt32(kvFormat?.precision.rawValue ?? 16)
        var kvStride = UInt32(kvFormat?.stride ?? 0)
        var kvValueBytes = UInt32(kvFormat?.valueBytes ?? 0)
        var kvGroupSize = UInt32(kvFormat?.groupSize ?? KVCacheManager.quantizationGroupSize)
        p1.setBytes(&kvBits, length: MemoryLayout<UInt32>.size, index: 14)
        p1.setBytes(&kvStride, length: MemoryLayout<UInt32>.size, index: 15)
        p1.setBytes(&kvValueBytes, length: MemoryLayout<UInt32>.size, index: 16)
        p1.setBytes(&kvGroupSize, length: MemoryLayout<UInt32>.size, index: 17)
        var useKeep = UInt32(keepMask == nil ? 0 : 1)
        p1.setBuffer(keepMask ?? emptyKeepMask, offset: 0, index: 18)
        p1.setBytes(&useKeep, length: MemoryLayout<UInt32>.size, index: 19)
        let partialGroups = geometry.partialThreadgroups
        p1.dispatchThreadgroups(
            MTLSize(width: partialGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        p1.releaseEncoder()

        guard let p2 = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let combinePSO = combinePipeline(
            headDim: headDim,
            numQHeads: numQHeads,
            numKVHeads: numKVHeads,
            numChunks: nChunks)
        p2.setComputePipelineState(combinePSO)
        p2.setBuffer(mPartial, offset: 0, index: 0)
        p2.setBuffer(dPartial, offset: 0, index: 1)
        p2.setBuffer(oPartial, offset: 0, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd2 = headDim
        var nc2 = UInt32(nChunks)
        p2.setBytes(&hd2, length: MemoryLayout<UInt32>.size, index: 4)
        p2.setBytes(&nc2, length: MemoryLayout<UInt32>.size, index: 5)
        let combineTGWidth = min(
            Self.threadsPerGroup,
            Int(combinePSO.maxTotalThreadsPerThreadgroup))
        p2.dispatchThreadgroups(
            MTLSize(width: Int(numQHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: combineTGWidth, height: 1, depth: 1))
        p2.releaseEncoder()
    }

    /// `1 / sqrt(head_dim)` — the classic transformer scaling. Used as the
    /// default for callers without a configured attention scale (and for the
    /// existing tests that pre-date the runtime scale arg).
    static func defaultScale(headDim: UInt32) -> Float {
        Float(1.0) / Float(headDim).squareRoot()
    }

    private static func specializedPipeline(
        _ context: MetalContext,
        _ name: String,
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        numChunks: UInt32? = nil,
        ringCapacity: UInt32? = nil
    ) throws -> MTLComputePipelineState {
        var constants = [
            MetalFunctionConstant(index: 60, value: .uint32(headDim)),
            MetalFunctionConstant(index: 61, value: .uint32(numQHeads)),
            MetalFunctionConstant(index: 62, value: .uint32(numKVHeads)),
            MetalFunctionConstant(index: 63, value: .bool(true)),
        ]
        if let numChunks {
            constants.append(MetalFunctionConstant(index: 65, value: .uint32(numChunks)))
        }
        if let ringCapacity {
            constants.append(MetalFunctionConstant(index: 69, value: .uint32(ringCapacity)))
        }
        return try context.pipeline(name, constants: constants)
    }

    private func partialPipeline(
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        numChunks: Int,
        useGQAPartial: Bool,
        ringCapacity: UInt32 = 0
    ) -> MTLComputePipelineState {
        // `attention_decode_gqa_swa_partial` sizes its threadgroup arrays to
        // `kAttnMaxQPerKV` (2) queries per KV head and *returns without writing
        // its partials* when the span is wider — so the combine pass would
        // normalize the previous layer's values instead of failing. The geometry
        // below already refuses to select this path above that span; stating the
        // limit here, where the kernel is chosen, means a caller that reaches it
        // another way fails loudly rather than quietly.
        if useGQAPartial {
            precondition(
                numKVHeads > 0 && numQHeads / numKVHeads <= 2,
                "attention_decode_gqa_swa_partial needs at most 2 queries "
                    + "per KV head; got \(numQHeads) queries and "
                    + "\(numKVHeads) KV heads")
        }
        if ringCapacity > 0 {
            let name =
                useGQAPartial ? "attention_decode_gqa_swa_partial" : "attention_decode_partial"
            let specializedChunks = numChunks == 16 ? Optional(UInt32(numChunks)) : nil
            do {
                return try Self.specializedPipeline(
                    ctx,
                    name,
                    headDim: headDim,
                    numQHeads: numQHeads,
                    numKVHeads: numKVHeads,
                    numChunks: specializedChunks,
                    ringCapacity: ringCapacity)
            } catch {
                preconditionFailure("failed to build KV ring attention pipeline: \(error)")
            }
        }
        if useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            if numChunks == 16 {
                return psoGQAPartialSWAChunks16
            }
            return psoGQAPartialSWA
        }
        if !useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return psoPartialSWA
        }
        if !useGQAPartial && headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            if numChunks == 16 {
                return psoPartialFullChunks16
            }
            return psoPartialFull
        }
        return useGQAPartial ? psoGQAPartial : psoPartial
    }

    private func combinePipeline(
        headDim: UInt32,
        numQHeads: UInt32,
        numKVHeads: UInt32,
        numChunks: Int
    ) -> MTLComputePipelineState {
        if headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return numChunks == 16 ? psoCombineSWAChunks16 : psoCombineSWA
        }
        if headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            return numChunks == 16 ? psoCombineFullChunks16 : psoCombineFull
        }
        return psoCombine
    }
}
