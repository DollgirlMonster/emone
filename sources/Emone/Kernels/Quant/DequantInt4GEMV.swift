import Foundation
import Metal

/// MLX-affine INT4 matrix-vector multiplication.
/// Eight SIMD groups process eight output rows per threadgroup.
final class DequantInt4GEMV {
    private struct Shape: Hashable {
        var m: UInt32
        var n: UInt32
    }

    private static let rowsPerThreadgroup = 8
    private static let realDecodeShapes: [Shape] = [
        Shape(m: 4096, n: 2816),
        Shape(m: 2048, n: 2816),
        Shape(m: 2816, n: 4096),
        Shape(m: 8192, n: 2816),
        Shape(m: 1024, n: 2816),
        Shape(m: 2816, n: 8192),
    ]

    private let pipeline: MTLComputePipelineState
    private let twoRowPipeline: MTLComputePipelineState
    private let specializedPipelines: [Shape: MTLComputePipelineState]
    private let specializedTwoRowPipelines: [Shape: MTLComputePipelineState]
    /// `encodeRows` over many inputs in one dispatch, generic and specialized
    /// on the same shapes as `pipeline`, so each input's arithmetic is compiled
    /// exactly as the per-input dispatch's is.
    private let manyXPipeline: MTLComputePipelineState
    private let specializedManyXPipelines: [Shape: MTLComputePipelineState]
    static let manyXBlock = 4
    /// `encodeSharedRows`: the same per-input arithmetic as `pipeline`, with
    /// each weight row read once for up to `sharedRowsBlock` inputs. Generic
    /// and specialized on the same shapes, like `manyXPipeline`.
    private let sharedRowsPipeline: MTLComputePipelineState
    private let specializedSharedRowsPipelines: [Shape: MTLComputePipelineState]
    /// The same with four output rows per simdgroup
    /// (`dequant_int4_gemv_rows4_simd`), each input's x loaded once for four
    /// weight rows.
    private let sharedRows4Pipeline: MTLComputePipelineState
    private let specializedSharedRows4Pipelines: [Shape: MTLComputePipelineState]
    /// `dequant_int4_gemv_kr_simd` pipelines: one per (shape, rows per
    /// simdgroup, inputs per dispatch), constant-folded on the shapes the
    /// others are (`shape` nil: the generic one). `prepareSharedRowsKR` makes
    /// the default ones up front; anything else is made on first use.
    private struct KRKey: Hashable {
        var shape: Shape?
        var rows: Int
        var inputs: Int
        /// `dequant_int4_gemv_kx_simd` (inputs streamed) instead of `kr`.
        var streamed = false
    }
    private let context: MetalContext
    private let foldedShapes: Set<Shape>
    /// The caller's `additionalShapes`, the ones `prepareSharedRowsKR` makes.
    private let callerShapes: [Shape]
    private var krPipelines: [KRKey: MTLComputePipelineState] = [:]
    /// `streamFromDefault` and `streamRowsDefault` for this instance (tests
    /// set them).
    var streamFrom: Int? = DequantInt4GEMV.streamFromDefault
    var streamRows: Int? = DequantInt4GEMV.streamRowsDefault
    private let krLock = NSLock()
    /// Inputs per weight read (`kInt4RowsBlock` in dequant_int4.metal).
    static let sharedRowsBlock = 8
    /// Output rows per threadgroup of `dequant_int4_gemv_rows4_simd`: eight
    /// simdgroups of `kInt4RowsPerSimd` (4) rows.
    static let sharedRows4PerThreadgroup = 32

    /// Which kernel `encodeSharedRows` runs. All give every output the bits
    /// of the one-input decode GEMV; they differ only in how many weight rows
    /// one simdgroup carries and how a block's work is ordered. `k1` ... `k8`
    /// are `dequant_int4_gemv_kr_simd` with that many rows per simdgroup and
    /// the inputs per dispatch fixed when its pipeline is made.
    enum SharedRowsKernel: String, CaseIterable, Sendable {
        case oneRow = "1"
        case fourRows = "4"
        case k1, k2, k4, k8

        /// Output rows per simdgroup of the `kr` kernel; nil for the others.
        var krRows: Int? {
            switch self {
            case .k1: return 1
            case .k2: return 2
            case .k4: return 4
            case .k8: return 8
            case .oneRow, .fourRows: return nil
            }
        }
    }

    /// EMONE_VERIFY_ROWS_GEMV=1, =4 or =k1, =k2, =k4, =k8 runs that kernel
    /// for every shape, for A/B timing; =rows runs the rule before the `kr`
    /// kernel (`rowsRule(m:n:)`); unset, `sharedRowsKernel(m:n:)` picks.
    static let sharedRowsKernelOverride =
        ProcessInfo.processInfo.environment["EMONE_VERIFY_ROWS_GEMV"]
        .flatMap(SharedRowsKernel.init(rawValue:))
    static let rowsRuleOverride =
        ProcessInfo.processInfo.environment["EMONE_VERIFY_ROWS_GEMV"] == "rows"

    /// Inputs per `kr` dispatch block: more inputs go as several blocks of
    /// this many (in one dispatch) and one smaller block on its own pipeline.
    /// Measured (M1 Max, 1e45f42, `EmoneBench head_rows`): two rows per
    /// simdgroup on the head cost 1.04, 1.32, 1.61, 1.89 ms at one to four
    /// inputs and 7.28 at eight in one block, against 3.78 for two blocks of
    /// four. A short last block inside the same dispatch (347f0a7, a live
    /// count checked in every input loop) made the kernel 1.7 to 3 times
    /// slower at two inputs and up, so the remainder keeps its own dispatch.
    static let krBlock = 4

    /// The most inputs `dequant_int4_gemv_kx_simd` compiles for
    /// (`kInt4KXInputsMax`).
    static let kxInputsMax = 16
    /// The most rows per simdgroup it carries (`kInt4KXRowsMax`): a `kr`
    /// choice of more (`EMONE_VERIFY_ROWS_GEMV=k8`) streams at this many,
    /// since the kernel clamps K and the grid has to match it.
    static let kxRowsMax = 4

    /// The most inputs one streamed block takes. Measured (M1 Max, f765f00,
    /// `EmoneBench head_rows`, two rows per simdgroup): the head at 5, 8 and
    /// 12 inputs in one block costs 2.31, 3.29 and 4.94 ms against 2.93, 3.78
    /// and 5.67 in blocks of four, but 20.4 ms at 16 against 7.56 (the
    /// accumulators no longer fit in registers), and a pass's 14 to 16 rows
    /// in one block cost 92 to 129 ms end to end. So 13 to 16 inputs go as
    /// two blocks of about half each (`streamRuns`).
    static let kxBlock = 12

    /// Where a `kr` call starts streaming its inputs through
    /// `dequant_int4_gemv_kx_simd` (in blocks of at most `kxBlock`, each
    /// weight row read once a block) instead of blocks of `krBlock`:
    /// `EMONE_VERIFY_ROWS_STREAM=<n>` from n inputs (at least two), `=0` or
    /// `=off` never; unset, from five, where one block of five already beats
    /// a block of four and one of one. The same bits every way.
    static let streamFromDefault: Int? = streamFrom(
        setting: ProcessInfo.processInfo.environment["EMONE_VERIFY_ROWS_STREAM"])
    static let streamFromUnset = 5

    static func streamFrom(setting: String?) -> Int? {
        guard let setting else { return streamFromUnset }
        if setting == "off" { return nil }
        guard let from = Int(setting) else { return streamFromUnset }
        return from <= 0 ? nil : max(2, from)
    }
    /// `EMONE_VERIFY_ROWS_STREAM_K=<k>` (1 ... 4): rows per simdgroup of the
    /// streamed kernel; unset, the `kr` rule's.
    static let streamRowsDefault: Int? =
        ProcessInfo.processInfo.environment["EMONE_VERIFY_ROWS_STREAM_K"]
        .flatMap { Int($0) }.flatMap { (1...4).contains($0) ? $0 : nil }

    /// Whether `count` inputs are streamed, streaming from `from` inputs (up
    /// to a verify pass's `kxInputsMax` rows; more go in blocks of four).
    static func streams(count: Int, from: Int?) -> Bool {
        guard let from else { return false }
        return count >= from && count <= kxInputsMax
    }

    /// The streamed dispatches for `count` inputs, as (blocks, inputs per
    /// block): one block up to `kxBlock`, else the fewest blocks of at most
    /// `kxBlock`, as even as they go, the larger ones first.
    static func streamRuns(count: Int) -> [(blocks: Int, inputs: Int)] {
        let parts = max(1, (count + kxBlock - 1) / kxBlock)
        let (base, extra) = count.quotientAndRemainder(dividingBy: parts)
        let runs: [(blocks: Int, inputs: Int)] = [(extra, base + 1), (parts - extra, base)]
        return runs.filter { $0.blocks > 0 && $0.inputs > 0 }
    }

    /// The `kr` kernel with two rows per simdgroup on projections of at
    /// least 2048 rows and one below. Measured (M1 Max, 3935c43, every output
    /// identical): at two to four inputs it is the fastest variant on every
    /// Qwen 3.6 shape, at four inputs the head 1.89 ms against 3.34 for four
    /// rows per simdgroup, 8192 x 2048 69.5 against 120.7 us, 4096 x 2048
    /// 38.4 against 65.5, 2048 x 4096 36.3 against 62.6; one row per
    /// simdgroup is faster at 512 x 2048 (9.1 against 10.6 us). Four and
    /// eight rows per simdgroup are no faster than `dequant_int4_gemv_rows4_simd`
    /// past one input.
    static func sharedRowsKernel(
        m: UInt32, n: UInt32,
        forced: SharedRowsKernel? = DequantInt4GEMV.sharedRowsKernelOverride,
        rowsRule: Bool = DequantInt4GEMV.rowsRuleOverride
    ) -> SharedRowsKernel {
        if let forced { return forced }
        if rowsRule { return Self.rowsRule(m: m, n: n) }
        return m >= 2_048 ? .k2 : .k1
    }

    /// The rule before the `kr` kernel: four rows per simdgroup only where
    /// both dimensions are large. Measured on Qwen 3.6 (M1 Max, 7a93351, 4
    /// and 8 verify rows, 30 GDN layers): faster on the large projections --
    /// GDN qkv 6.7 against 8.1 ms at 8 rows -- and slower on the small ones,
    /// whose M / 32 threadgroups leave most of the GPU idle: the shared expert
    /// (512-wide) 12.3 against 4.8, GDN a and b (32 x 2048) 3.8 against 1.1.
    static func rowsRule(m: UInt32, n: UInt32) -> SharedRowsKernel {
        m >= 2_048 && n >= 2_048 ? .fourRows : .oneRow
    }

    /// `additionalShapes` compiles extra constant-folded variants for
    /// Qwen 3.6's decode shapes. Measured: an unspecialized
    /// 4096x2048 GEMV runs at 102 GB/s, the specialized one at 141 GB/s.
    init(
        context: MetalContext,
        additionalShapes: [(m: Int, n: Int)] = []
    ) throws {
        self.context = context
        self.pipeline = try context.pipeline(
            "dequant_int4_gemv_simd",
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)
        self.twoRowPipeline = try context.pipeline(
            "dequant_int4_gemv2_simd",
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)
        self.manyXPipeline = try context.pipeline(
            "dequant_int4_gemv_simd_many_x",
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)
        self.sharedRowsPipeline = try context.pipeline(
            "dequant_int4_gemv_rows_simd",
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)
        self.sharedRows4Pipeline = try context.pipeline(
            "dequant_int4_gemv_rows4_simd",
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)

        let shapes =
            Self.realDecodeShapes
            + additionalShapes.map { Shape(m: UInt32($0.m), n: UInt32($0.n)) }
        var specializedPipelines: [Shape: MTLComputePipelineState] = [:]
        var specializedTwoRowPipelines: [Shape: MTLComputePipelineState] = [:]
        var specializedManyXPipelines: [Shape: MTLComputePipelineState] = [:]
        var specializedSharedRowsPipelines: [Shape: MTLComputePipelineState] = [:]
        var specializedSharedRows4Pipelines: [Shape: MTLComputePipelineState] = [:]
        for shape in shapes {
            let folded = [
                MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 22, value: .bool(true)),
            ]
            specializedSharedRowsPipelines[shape] = try context.pipeline(
                "dequant_int4_gemv_rows_simd", constants: folded,
                maxTotalThreadsPerThreadgroup: 512)
            specializedSharedRows4Pipelines[shape] = try context.pipeline(
                "dequant_int4_gemv_rows4_simd", constants: folded,
                maxTotalThreadsPerThreadgroup: 512)
            specializedManyXPipelines[shape] = try context.pipeline(
                "dequant_int4_gemv_simd_many_x",
                constants: [
                    MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                    MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                    MetalFunctionConstant(index: 22, value: .bool(true)),
                ],
                maxTotalThreadsPerThreadgroup: 512)
            specializedPipelines[shape] = try context.pipeline(
                "dequant_int4_gemv_simd",
                constants: [
                    MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                    MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                    MetalFunctionConstant(index: 22, value: .bool(true)),
                ],
                maxTotalThreadsPerThreadgroup: 512)
            specializedTwoRowPipelines[shape] = try context.pipeline(
                "dequant_int4_gemv2_simd",
                constants: [
                    MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                    MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                    MetalFunctionConstant(index: 22, value: .bool(true)),
                ],
                maxTotalThreadsPerThreadgroup: 512)
        }
        self.specializedPipelines = specializedPipelines
        self.specializedTwoRowPipelines = specializedTwoRowPipelines
        self.specializedManyXPipelines = specializedManyXPipelines
        self.specializedSharedRowsPipelines = specializedSharedRowsPipelines
        self.specializedSharedRows4Pipelines = specializedSharedRows4Pipelines
        self.foldedShapes = Set(shapes)
        var callerShapes: [Shape] = []
        for (m, n) in additionalShapes {
            let shape = Shape(m: UInt32(m), n: UInt32(n))
            if !callerShapes.contains(shape) { callerShapes.append(shape) }
        }
        self.callerShapes = callerShapes
    }

    /// Makes the `kr` pipelines `encodeSharedRows` picks by default, for one
    /// to `krBlock` inputs: on each of the caller's folded shapes, and the
    /// generic ones at one and two rows per simdgroup (the context's cache
    /// shares those with every instance). Otherwise each is compiled the
    /// first time a verify pass needs it, inside the pass.
    func prepareSharedRowsKR() throws {
        for inputs in 1...Self.krBlock {
            for shape in callerShapes {
                if let rows = Self.sharedRowsKernel(m: shape.m, n: shape.n).krRows {
                    _ = try krPipeline(m: shape.m, n: shape.n, rows: rows, inputs: inputs)
                }
            }
            for rows in [1, 2] {
                _ = try krPipeline(shape: nil, rows: rows, inputs: inputs)
            }
        }
        // And the streamed blocks a verify pass of up to `kxInputsMax` rows
        // dispatches (`EMONE_VERIFY_ROWS_STREAM`).
        let streamedBlocks = Set(
            (2...Self.kxInputsMax).filter { Self.streams(count: $0, from: streamFrom) }
                .flatMap { Self.streamRuns(count: $0).map(\.inputs) })
        for inputs in streamedBlocks.sorted() {
            for shape in callerShapes {
                if let rows = Self.sharedRowsKernel(m: shape.m, n: shape.n).krRows {
                    _ = try krPipeline(
                        m: shape.m, n: shape.n, rows: streamRows ?? rows,
                        inputs: inputs, streamed: true)
                }
            }
            for rows in streamRows.map({ [$0] }) ?? [1, 2] {
                _ = try krPipeline(shape: nil, rows: rows, inputs: inputs, streamed: true)
            }
        }
    }

    func encode(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        scales: MTLBuffer,
        scalesOffset: Int = 0,
        biases: MTLBuffer,
        biasesOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        m: UInt32,
        n: UInt32
    ) throws {
        try encodeRows(
            commandBuffer: commandBuffer,
            weights: weights, weightsOffset: weightsOffset,
            scales: scales, scalesOffset: scalesOffset,
            biases: biases, biasesOffset: biasesOffset,
            x: x, y: y, rows: .single(xOffset: xOffset, yOffset: yOffset),
            m: m, n: n)
    }

    /// `encode` for several independent rows in one encoder (see `GEMVRows`).
    func encodeRows(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        biases: MTLBuffer, biasesOffset: Int = 0,
        x: MTLBuffer, y: MTLBuffer, rows: GEMVRows,
        m: UInt32, n: UInt32
    ) throws {
        precondition(
            n % UInt32(Quantization.groupSize) == 0,
            "N must be a multiple of \(Quantization.groupSize)")
        // The kernel reads packed weights through a `ushort*`; the repacker
        // guarantees two-byte sub-tensor alignment but not four-byte alignment.
        precondition(
            weightsOffset % 2 == 0,
            "dequant_int4_gemv_simd needs a 2-aligned weightsOffset, got \(weightsOffset)")
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let half = MemoryLayout<Float16>.stride
        // The body reads x as half4, so each input row must stay 8-byte aligned.
        if rows.count > 1, rows.xRowStride % 8 == 0, rows.xOffset % 8 == 0,
            rows.yRowStride % half == 0
        {
            encoder.setComputePipelineState(
                specializedManyXPipelines[Shape(m: m, n: n)] ?? manyXPipeline)
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(x, offset: rows.xOffset, index: 3)
            encoder.setBuffer(y, offset: rows.yOffset, index: 4)
            var params = (
                m, n, UInt32(rows.count), UInt32(rows.xRowStride / half),
                UInt32(rows.yRowStride / half)
            )
            encoder.setBytes(&params.0, length: 4, index: 5)
            encoder.setBytes(&params.1, length: 4, index: 6)
            encoder.setBytes(&params.2, length: 4, index: 7)
            encoder.setBytes(&params.3, length: 4, index: 8)
            encoder.setBytes(&params.4, length: 4, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(
                    width: (Int(m) + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
                    height: (rows.count + Self.manyXBlock - 1) / Self.manyXBlock, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
            encoder.releaseEncoder()
            return
        }
        encoder.setComputePipelineState(
            specializedPipelines[Shape(m: m, n: n)] ?? pipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(x, offset: rows.xOffset, index: 3)
        encoder.setBuffer(y, offset: rows.yOffset, index: 4)
        var mValue = m
        var nValue = n
        encoder.setBytes(&mValue, length: MemoryLayout<UInt32>.size, index: 5)
        encoder.setBytes(&nValue, length: MemoryLayout<UInt32>.size, index: 6)

        let threadgroupSize = MTLSize(
            width: 32 * Self.rowsPerThreadgroup,
            height: 1,
            depth: 1)
        let threadgroupCount = MTLSize(
            width: (Int(m) + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
            height: 1,
            depth: 1)
        rows.dispatch(
            encoder, xIndex: 3, yIndex: 4,
            threadgroups: threadgroupCount, threadsPerThreadgroup: threadgroupSize)
        encoder.releaseEncoder()
    }

    /// Several independent inputs through one projection with each weight
    /// row read once per block of inputs (`krBlock` for the `kr` kernel,
    /// `sharedRowsBlock` for the others), every output the same bits as
    /// `encode` on that input alone (see `dequant_int4_gemv_kr_simd`,
    /// `dequant_int4_gemv_rows_simd` and `dequant_int4_gemv_rows4_simd`;
    /// `kernel` picks one, by default `sharedRowsKernel(m:n:)`).
    /// Returns false, encoding nothing, when the rows are not laid out for
    /// the kernel's half4 loads; the caller then takes another path.
    func encodeSharedRows(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        biases: MTLBuffer, biasesOffset: Int = 0,
        x: MTLBuffer, y: MTLBuffer, rows: GEMVRows,
        m: UInt32, n: UInt32, kernel: SharedRowsKernel? = nil
    ) throws -> Bool {
        let half = MemoryLayout<Float16>.stride
        guard rows.count > 0, n % UInt32(Quantization.groupSize) == 0, weightsOffset % 2 == 0,
            rows.xOffset % 8 == 0, rows.xRowStride % 8 == 0,
            rows.yOffset % half == 0, rows.yRowStride % half == 0
        else { return false }
        let chosen = kernel ?? Self.sharedRowsKernel(m: m, n: n)
        if let rowsPerSimd = chosen.krRows {
            try encodeSharedRowsKR(
                commandBuffer: commandBuffer,
                weights: weights, weightsOffset: weightsOffset,
                scales: scales, scalesOffset: scalesOffset,
                biases: biases, biasesOffset: biasesOffset,
                x: x, y: y, rows: rows, m: m, n: n, rowsPerSimd: rowsPerSimd)
            return true
        }
        guard let encoder = commandBuffer.timedComputeEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let shape = Shape(m: m, n: n)
        let fourRows = chosen == .fourRows
        encoder.setComputePipelineState(
            fourRows
                ? specializedSharedRows4Pipelines[shape] ?? sharedRows4Pipeline
                : specializedSharedRowsPipelines[shape] ?? sharedRowsPipeline)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(x, offset: rows.xOffset, index: 3)
        encoder.setBuffer(y, offset: rows.yOffset, index: 4)
        var params = (
            m, n, UInt32(rows.count), UInt32(rows.xRowStride / half),
            UInt32(rows.yRowStride / half)
        )
        encoder.setBytes(&params.0, length: 4, index: 5)
        encoder.setBytes(&params.1, length: 4, index: 6)
        encoder.setBytes(&params.2, length: 4, index: 7)
        encoder.setBytes(&params.3, length: 4, index: 8)
        encoder.setBytes(&params.4, length: 4, index: 9)
        let outputRowsPerThreadgroup =
            fourRows ? Self.sharedRows4PerThreadgroup : Self.rowsPerThreadgroup
        encoder.dispatchThreadgroups(
            MTLSize(
                width: (Int(m) + outputRowsPerThreadgroup - 1) / outputRowsPerThreadgroup,
                height: (rows.count + Self.sharedRowsBlock - 1) / Self.sharedRowsBlock,
                depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
        encoder.releaseEncoder()
        return true
    }

    /// `encodeSharedRows` on `dequant_int4_gemv_kr_simd`: the inputs in
    /// blocks of `krBlock`, then the remainder as one smaller block, each
    /// dispatch on the pipeline sized to its block; or, when `streams`, as
    /// the blocks of `dequant_int4_gemv_kx_simd` `streamRuns` gives. The
    /// caller has checked the layout.
    private func encodeSharedRowsKR(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int,
        scales: MTLBuffer, scalesOffset: Int,
        biases: MTLBuffer, biasesOffset: Int,
        x: MTLBuffer, y: MTLBuffer, rows: GEMVRows,
        m: UInt32, n: UInt32, rowsPerSimd: Int
    ) throws {
        let half = MemoryLayout<Float16>.stride
        let streamed = Self.streams(count: rows.count, from: streamFrom)
        let k = streamed ? min(streamRows ?? rowsPerSimd, Self.kxRowsMax) : rowsPerSimd
        let remainder = rows.count % Self.krBlock
        let runs: [(blocks: Int, inputs: Int)] =
            streamed
            ? Self.streamRuns(count: rows.count)
            : [(rows.count / Self.krBlock, Self.krBlock), (remainder > 0 ? 1 : 0, remainder)]
        var done = 0
        for (blocks, inputs) in runs where blocks > 0 {
            let pipeline = try krPipeline(
                m: m, n: n, rows: k, inputs: inputs, streamed: streamed)
            guard let encoder = commandBuffer.timedComputeEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(x, offset: rows.xOffset + done * rows.xRowStride, index: 3)
            encoder.setBuffer(y, offset: rows.yOffset + done * rows.yRowStride, index: 4)
            var params = (
                m, n, UInt32(blocks * inputs), UInt32(rows.xRowStride / half),
                UInt32(rows.yRowStride / half)
            )
            encoder.setBytes(&params.0, length: 4, index: 5)
            encoder.setBytes(&params.1, length: 4, index: 6)
            encoder.setBytes(&params.2, length: 4, index: 7)
            encoder.setBytes(&params.3, length: 4, index: 8)
            encoder.setBytes(&params.4, length: 4, index: 9)
            let outputRows = Self.rowsPerThreadgroup * k
            encoder.dispatchThreadgroups(
                MTLSize(
                    width: (Int(m) + outputRows - 1) / outputRows,
                    height: blocks, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
            encoder.releaseEncoder()
            done += blocks * inputs
        }
    }

    /// The `kr` pipeline for this shape (folded if it is one of the folded
    /// shapes, else the generic one), rows per simdgroup and inputs per
    /// dispatch, made once.
    private func krPipeline(
        m: UInt32, n: UInt32, rows: Int, inputs: Int, streamed: Bool = false
    ) throws -> MTLComputePipelineState {
        let shape = Shape(m: m, n: n)
        return try krPipeline(
            shape: foldedShapes.contains(shape) ? shape : nil, rows: rows, inputs: inputs,
            streamed: streamed)
    }

    /// `shape` nil: the generic pipeline. `streamed`: the `kx` kernel.
    private func krPipeline(
        shape: Shape?, rows: Int, inputs: Int, streamed: Bool = false
    ) throws -> MTLComputePipelineState {
        let key = KRKey(shape: shape, rows: rows, inputs: inputs, streamed: streamed)
        krLock.lock()
        defer { krLock.unlock() }
        if let made = krPipelines[key] { return made }
        var constants = [
            MetalFunctionConstant(index: 27, value: .uint32(UInt32(rows))),
            MetalFunctionConstant(index: 28, value: .uint32(UInt32(inputs))),
        ]
        if let shape {
            constants += [
                MetalFunctionConstant(index: 20, value: .uint32(shape.m)),
                MetalFunctionConstant(index: 21, value: .uint32(shape.n)),
                MetalFunctionConstant(index: 22, value: .bool(true)),
            ]
        }
        let made = try context.pipeline(
            streamed ? "dequant_int4_gemv_kx_simd" : "dequant_int4_gemv_kr_simd",
            constants: constants, maxTotalThreadsPerThreadgroup: 512)
        krPipelines[key] = made
        return made
    }

    func encodeTwoRows(
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, weightsOffset: Int = 0,
        scales: MTLBuffer, scalesOffset: Int = 0,
        biases: MTLBuffer, biasesOffset: Int = 0,
        x: MTLBuffer, xOffset: Int = 0,
        y: MTLBuffer, yOffset: Int = 0,
        m: UInt32, n: UInt32
    ) throws {
        precondition(n % UInt32(Quantization.groupSize) == 0)
        precondition(weightsOffset % 2 == 0)
        try encodeTwoRowsShared(
            commandBuffer: commandBuffer,
            pipeline: specializedTwoRowPipelines[Shape(m: m, n: n)] ?? twoRowPipeline,
            weights: weights, weightsOffset: weightsOffset,
            scales: scales, scalesOffset: scalesOffset,
            biases: biases, biasesOffset: biasesOffset,
            x: x, xOffset: xOffset,
            y: y, yOffset: yOffset,
            m: m, n: n)
    }
}
