import Foundation
import Metal
import Testing

@testable import Emone

/// `DequantInt4GEMV.encodeSharedRows` (`EMONE_VERIFY_ROWS`) reads each weight
/// row once for up to eight inputs. It is only worth having because every
/// output is still the bits decode's one-input GEMV writes for that input, so
/// it is held to that bit for bit, on every kernel (one and four output rows
/// per simdgroup, and the `kr` kernel at 1, 2, 4 and 8 rows per simdgroup):
/// one input, partial and full input blocks, two blocks (and for `kr` a full
/// block plus a smaller remainder block), a group count with a scalar
/// remainder, output counts that leave a multi-row kernel a partial
/// simdgroup or idle ones, strided rows, and a constant-folded shape against
/// the constant-folded one-input pipeline, and the folded head shape against
/// the generic one.
@Suite struct Int4SharedRowsTests {

    private struct LCG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state >> 33
        }
        mutating func unit() -> Float { Float(next() % 20_001) / 10_000 - 1 }
    }

    private static func bf16(_ value: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: value.bitPattern >> 16)
    }

    private static func buffer<T>(_ ctx: MetalContext, _ values: [T]) throws -> MTLBuffer {
        try #require(
            values.withUnsafeBytes { raw in
                raw.baseAddress.flatMap {
                    ctx.device.makeBuffer(bytes: $0, length: raw.count, options: .storageModeShared)
                }
            })
    }

    private static func zeroed(_ ctx: MetalContext, bytes: Int) throws -> MTLBuffer {
        let made = try #require(ctx.device.makeBuffer(length: bytes, options: .storageModeShared))
        memset(made.contents(), 0, bytes)
        return made
    }

    /// The class with streaming off, so a `kr` kernel runs its blocks of four
    /// at every count.
    private static func blocksOfFour(
        _ ctx: MetalContext, additionalShapes: [(m: Int, n: Int)] = []
    ) throws -> DequantInt4GEMV {
        let gemv = try DequantInt4GEMV(context: ctx, additionalShapes: additionalShapes)
        gemv.streamFrom = nil
        return gemv
    }

    /// (m, n, inputs): 320 is five groups of 64, one full block of four and a
    /// remainder group; 16 inputs are two blocks of eight (four of four for
    /// the `kr` kernel, which takes 5, 9 and 13 as blocks of four and one
    /// more). For the four-row kernel 42 and 38 end on a simdgroup of two
    /// rows, and 24 leaves two of a threadgroup's eight simdgroups with no
    /// rows.
    @Test(
        arguments: DequantInt4GEMV.SharedRowsKernel.allCases,
        [
            (48, 256, 1), (48, 256, 5), (48, 256, 8), (40, 320, 13), (24, 512, 16),
            (42, 256, 3), (38, 320, 9),
        ])
    func sharedRowsMatchTheDecodeGEMVExactly(
        kernel: DequantInt4GEMV.SharedRowsKernel, shape: (Int, Int, Int)
    ) throws {
        let ctx = try MetalContext()
        let (m, n, inputs) = shape
        try Self.check(
            ctx, try Self.blocksOfFour(ctx), kernel: kernel, m: m, n: n, inputs: inputs)
    }

    /// Rows further apart than one input or one output, as a chunk's scratch
    /// can lay them out.
    @Test(arguments: DequantInt4GEMV.SharedRowsKernel.allCases)
    func stridedRowsMatchTheDecodeGEMVExactly(kernel: DequantInt4GEMV.SharedRowsKernel) throws {
        let ctx = try MetalContext()
        try Self.check(
            ctx, try Self.blocksOfFour(ctx), kernel: kernel, m: 40, n: 256, inputs: 11,
            xPad: 64, yPad: 6)
    }

    /// A shape the class constant-folds, as it does Qwen 3.6's decode shapes:
    /// the folded rows pipeline against the folded one-input pipeline.
    @Test(arguments: DequantInt4GEMV.SharedRowsKernel.allCases)
    func constantFoldedShapeMatchesTheDecodeGEMVExactly(
        kernel: DequantInt4GEMV.SharedRowsKernel
    ) throws {
        let ctx = try MetalContext()
        let gemv = try Self.blocksOfFour(ctx, additionalShapes: [(m: 64, n: 512)])
        try Self.check(ctx, gemv, kernel: kernel, m: 64, n: 512, inputs: 9)
    }

    /// The pipelines `prepareSharedRowsKR` makes up front (folded shapes at
    /// their default rows per simdgroup, and the generic ones; blocks of four
    /// below five inputs and streamed blocks from five) are the ones the
    /// default choice then encodes with, every output still decode's.
    @Test func preparedKRPipelinesMatchTheDecodeGEMVExactly() throws {
        let ctx = try MetalContext()
        let shapes = [(m: 2_048, n: 256), (m: 64, n: 512)]
        let gemv = try DequantInt4GEMV(context: ctx, additionalShapes: shapes)
        gemv.streamFrom = DequantInt4GEMV.streamFromUnset
        try gemv.prepareSharedRowsKR()
        for (m, n) in shapes + [(m: 40, n: 320)] {
            let kernel = DequantInt4GEMV.sharedRowsKernel(
                m: UInt32(m), n: UInt32(n), forced: nil, rowsRule: false)
            for inputs in [1, 3, 4, 6, 8, 12, 13, 16] {
                try Self.check(ctx, gemv, kernel: kernel, m: m, n: n, inputs: inputs)
            }
        }
    }

    /// The streamed kernel (`EMONE_VERIFY_ROWS_STREAM`): counts from two up,
    /// one block to twelve and two from thirteen, at the rule's and at one,
    /// two and four rows per simdgroup, with partial simdgroups (42 rows), a
    /// scalar remainder group (320), a folded shape, strided rows and the
    /// prepared pipelines, every output decode's.
    @Test(arguments: [nil, 1, 2, 4] as [Int?])
    func streamedRowsMatchTheDecodeGEMVExactly(rowsPerSimd: Int?) throws {
        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx, additionalShapes: [(m: 64, n: 512)])
        gemv.streamFrom = 2
        gemv.streamRows = rowsPerSimd
        try gemv.prepareSharedRowsKR()
        for (m, n) in [(48, 256), (42, 320), (64, 512)] {
            for inputs in [2, 3, 5, 8, 12, 13, 15, 16] {
                try Self.check(ctx, gemv, kernel: .k2, m: m, n: n, inputs: inputs)
            }
        }
        try Self.check(ctx, gemv, kernel: .k1, m: 40, n: 256, inputs: 11, xPad: 64, yPad: 6)
        // A `kr` choice of more rows per simdgroup than the streamed kernel
        // carries streams at its four.
        try Self.check(ctx, gemv, kernel: .k8, m: 42, n: 320, inputs: 9)
    }

    /// Which counts stream: from `EMONE_VERIFY_ROWS_STREAM`'s count (at
    /// least two; five unset, none at 0 or off) up to sixteen; and how they
    /// split: one block to twelve, two near-even blocks from thirteen.
    @Test func streamedCountsFollowTheSetting() {
        #expect(DequantInt4GEMV.streamFrom(setting: nil) == 5)
        #expect(DequantInt4GEMV.streamFrom(setting: "0") == nil)
        #expect(DequantInt4GEMV.streamFrom(setting: "off") == nil)
        #expect(DequantInt4GEMV.streamFrom(setting: "1") == 2)
        #expect(DequantInt4GEMV.streamFrom(setting: "8") == 8)
        #expect(!DequantInt4GEMV.streams(count: 5, from: nil))
        #expect(!DequantInt4GEMV.streams(count: 4, from: 5))
        #expect(DequantInt4GEMV.streams(count: 5, from: 5))
        #expect(DequantInt4GEMV.streams(count: 16, from: 5))
        #expect(!DequantInt4GEMV.streams(count: 17, from: 5))
        #expect(DequantInt4GEMV.streams(count: 2, from: 2))
        let runs = { (count: Int) in
            DequantInt4GEMV.streamRuns(count: count).map { [$0.blocks, $0.inputs] }
        }
        #expect(runs(5) == [[1, 5]])
        #expect(runs(12) == [[1, 12]])
        #expect(runs(13) == [[1, 7], [1, 6]])
        #expect(runs(14) == [[2, 7]])
        #expect(runs(15) == [[1, 8], [1, 7]])
        #expect(runs(16) == [[2, 8]])
    }

    /// The LM head's shape class (n = 2048, eight full blocks, m not a
    /// multiple of 32) folded, as the runner folds the head
    /// (`RealForwardRunner.foldHeadShape`): the folded rows pipelines against
    /// the folded one-input pipeline, which the verify block needs, and
    /// against the generic one, which the head ran before it was folded. So
    /// folding moves neither decode's head numerics nor the verify block's.
    @Test(arguments: DequantInt4GEMV.SharedRowsKernel.allCases)
    func foldedHeadShapeMatchesTheGenericGEMVExactly(
        kernel: DequantInt4GEMV.SharedRowsKernel
    ) throws {
        let ctx = try MetalContext()
        let (m, n) = (1_002, 2_048)
        let folded = try DequantInt4GEMV(context: ctx, additionalShapes: [(m: m, n: n)])
        let generic = try DequantInt4GEMV(context: ctx)
        for inputs in [1, 4, 8] {
            try Self.check(ctx, folded, kernel: kernel, m: m, n: n, inputs: inputs)
            try Self.check(
                ctx, folded, kernel: kernel, m: m, n: n, inputs: inputs, reference: generic)
        }
    }

    /// The head's two-row pipeline (an MTP verify's `encodeLogitsPair`) is
    /// folded with it: folded and generic write the same bits.
    @Test func foldedHeadShapeTwoRowsMatchTheGenericTwoRows() throws {
        let ctx = try MetalContext()
        let (m, n) = (1_002, 2_048)
        var rng = LCG(state: 2_048_002)
        let groups = m * n / Quantization.groupSize
        let weights = try Self.buffer(
            ctx, (0..<(m * n / 2)).map { _ in UInt8(rng.next() & 0xFF) })
        let scales = try Self.buffer(
            ctx, (0..<groups).map { _ in Self.bf16(0.01 + abs(rng.unit()) * 0.05) })
        let biases = try Self.buffer(
            ctx, (0..<groups).map { _ in Self.bf16(rng.unit() * 0.1) })
        let x = try Self.buffer(ctx, (0..<(2 * n)).map { _ in Float16(rng.unit()) })
        let bytes = 2 * m * MemoryLayout<Float16>.stride
        let outputs = try [Self.zeroed(ctx, bytes: bytes), Self.zeroed(ctx, bytes: bytes)]
        let gemvs = try [
            DequantInt4GEMV(context: ctx, additionalShapes: [(m: m, n: n)]),
            DequantInt4GEMV(context: ctx),
        ]
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for (gemv, y) in zip(gemvs, outputs) {
            try gemv.encodeTwoRows(
                commandBuffer: cb, weights: weights, scales: scales, biases: biases,
                x: x, y: y, m: UInt32(m), n: UInt32(n))
        }
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect(memcmp(outputs[0].contents(), outputs[1].contents(), bytes) == 0)
        let untouched = try Self.zeroed(ctx, bytes: bytes)
        #expect(memcmp(untouched.contents(), outputs[0].contents(), bytes) != 0)
    }

    /// `gemv`'s shared rows against one-input dispatches of `reference`
    /// (by default `gemv` itself), bit for bit.
    private static func check(
        _ ctx: MetalContext, _ gemv: DequantInt4GEMV, kernel: DequantInt4GEMV.SharedRowsKernel,
        m: Int, n: Int, inputs: Int, xPad: Int = 0, yPad: Int = 0,
        reference: DequantInt4GEMV? = nil
    ) throws {
        var rng = LCG(state: UInt64(m * 131 + n * 7 + inputs))
        let groups = m * n / Quantization.groupSize
        let weights = try buffer(ctx, (0..<(m * n / 2)).map { _ in UInt8(rng.next() & 0xFF) })
        let scales = try buffer(ctx, (0..<groups).map { _ in bf16(0.01 + abs(rng.unit()) * 0.05) })
        let biases = try buffer(ctx, (0..<groups).map { _ in bf16(rng.unit() * 0.1) })
        let xStride = n + xPad
        let yStride = m + yPad
        let x = try buffer(ctx, (0..<(inputs * xStride)).map { _ in Float16(rng.unit()) })
        let half = MemoryLayout<Float16>.stride
        let bytes = inputs * yStride * half
        let perInput = try zeroed(ctx, bytes: bytes)
        let shared = try zeroed(ctx, bytes: bytes)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for row in 0..<inputs {
            try (reference ?? gemv).encode(
                commandBuffer: cb, weights: weights, scales: scales, biases: biases,
                x: x, xOffset: row * xStride * half, y: perInput, yOffset: row * yStride * half,
                m: UInt32(m), n: UInt32(n))
        }
        let encoded = try gemv.encodeSharedRows(
            commandBuffer: cb, weights: weights, scales: scales, biases: biases,
            x: x, y: shared,
            rows: GEMVRows(
                xOffset: 0, xRowStride: xStride * half, yOffset: 0, yRowStride: yStride * half,
                count: inputs),
            m: UInt32(m), n: UInt32(n), kernel: kernel)
        #expect(encoded)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect(
            memcmp(perInput.contents(), shared.contents(), bytes) == 0,
            "\(kernel) m=\(m) n=\(n) inputs=\(inputs)")
        let untouched = try zeroed(ctx, bytes: bytes)
        #expect(memcmp(untouched.contents(), shared.contents(), bytes) != 0)
    }

    /// The shape rule: the `kr` kernel with two rows per simdgroup from 2048
    /// rows up and one below; the rule before it (=rows) puts four rows per
    /// simdgroup on large projections only; an override wins for every shape.
    @Test func kernelChoiceFollowsTheShape() {
        typealias Kernel = DequantInt4GEMV.SharedRowsKernel
        let pick = { (m: UInt32, n: UInt32, forced: Kernel?) in
            DequantInt4GEMV.sharedRowsKernel(m: m, n: n, forced: forced, rowsRule: false)
        }
        #expect(pick(248_320, 2_048, nil) == .k2)
        #expect(pick(8_192, 2_048, nil) == .k2)
        #expect(pick(2_048, 4_096, nil) == .k2)
        #expect(pick(2_048, 512, nil) == .k2)
        #expect(pick(512, 2_048, nil) == .k1)
        #expect(pick(32, 2_048, nil) == .k1)
        #expect(pick(8_192, 2_048, .oneRow) == .oneRow)
        #expect(pick(32, 2_048, .fourRows) == .fourRows)
        #expect(pick(8_192, 2_048, .k4) == .k4)
        let before = { (m: UInt32, n: UInt32) in
            DequantInt4GEMV.sharedRowsKernel(m: m, n: n, forced: nil, rowsRule: true)
        }
        #expect(before(8_192, 2_048) == .fourRows)
        #expect(before(2_048, 4_096) == .fourRows)
        #expect(before(512, 2_048) == .oneRow)
        #expect(before(2_048, 512) == .oneRow)
        #expect(before(32, 2_048) == .oneRow)
    }

    /// EMONE_VERIFY_ROWS_GEMV names a kernel by its raw value.
    @Test func kernelNamesParse() {
        typealias Kernel = DequantInt4GEMV.SharedRowsKernel
        #expect(Kernel(rawValue: "1") == .oneRow)
        #expect(Kernel(rawValue: "4") == .fourRows)
        #expect(Kernel(rawValue: "k2") == .k2)
        #expect(Kernel(rawValue: "k8") == .k8)
        #expect(Kernel(rawValue: "k3") == nil)
        #expect(Kernel.k4.krRows == 4)
        #expect(Kernel.fourRows.krRows == nil)
    }

    /// Rows the kernels' half4 loads cannot take are refused, not misread.
    @Test(arguments: DequantInt4GEMV.SharedRowsKernel.allCases)
    func misalignedRowsAreRefused(kernel: DequantInt4GEMV.SharedRowsKernel) throws {
        let ctx = try MetalContext()
        let gemv = try DequantInt4GEMV(context: ctx)
        let scratch = try Self.zeroed(ctx, bytes: 4_096)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let encoded = try gemv.encodeSharedRows(
            commandBuffer: cb, weights: scratch, scales: scratch, biases: scratch,
            x: scratch, y: scratch,
            rows: GEMVRows(xOffset: 0, xRowStride: 6, yOffset: 0, yRowStride: 16, count: 2),
            m: 8, n: 64, kernel: kernel)
        #expect(!encoded)
    }
}
