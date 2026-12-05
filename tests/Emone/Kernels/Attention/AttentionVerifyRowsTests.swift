import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

/// `Attention.encodeFullRows` runs a verify block's full attention as one
/// pass-1 and one pass-2 dispatch. Each row has to be the bits `encodeFull`
/// writes for that token at its own sequence length, which is what the decode
/// step computes, so the speculative loop accepts exactly what decode would.
@Suite struct AttentionVerifyRowsTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let headDim: Int
        let numQHeads: Int
        let numKVHeads: Int
        let firstSeqLen: Int
        let rows: Int
        var testDescription: String {
            "hd\(headDim) q\(numQHeads) kv\(numKVHeads) from \(firstSeqLen) x\(rows)"
        }
    }

    static let cases: [Case] = [
        // Qwen 3.6 full attention; the chunk length steps from 63 to 64 inside
        // the block, so rows split their keys differently.
        Case(headDim: 256, numQHeads: 16, numKVHeads: 2, firstSeqLen: 1_000, rows: 16),
        // Fewer keys than chunks: the chunk count itself changes row to row.
        Case(headDim: 256, numQHeads: 16, numKVHeads: 2, firstSeqLen: 3, rows: 16),
        // Decode's specialized pipelines: the 16-chunk combine for every row,
        // then a block that straddles it (two pass-2 dispatches).
        Case(headDim: 512, numQHeads: 16, numKVHeads: 2, firstSeqLen: 100, rows: 5),
        Case(headDim: 512, numQHeads: 16, numKVHeads: 2, firstSeqLen: 10, rows: 8),
        Case(headDim: 256, numQHeads: 16, numKVHeads: 8, firstSeqLen: 64, rows: 4),
        // A generic shape with fewer dims than threads, and a single row.
        Case(headDim: 128, numQHeads: 8, numKVHeads: 2, firstSeqLen: 33, rows: 7),
        Case(headDim: 256, numQHeads: 16, numKVHeads: 2, firstSeqLen: 50, rows: 1),
    ]

    private static func halves(_ count: Int, _ rng: inout SplitMix64) -> [Float16] {
        (0..<count).map { _ in Float16(rng.uniform(-1, 1)) }
    }

    /// Rows that differ from the per-row decode output, by raw FP16 bits.
    private static func differingRows(
        _ a: MTLBuffer, _ b: MTLBuffer, rows: Int, rowElements: Int
    ) -> [Int] {
        let lhs = a.contents().bindMemory(to: UInt16.self, capacity: rows * rowElements)
        let rhs = b.contents().bindMemory(to: UInt16.self, capacity: rows * rowElements)
        return (0..<rows).filter { row in
            let base = row * rowElements
            return (0..<rowElements).contains { lhs[base + $0] != rhs[base + $0] }
        }
    }

    /// `simd`: decode on the simdgroup pass 1 at every length
    /// (`decodeSimdOverride`), the block on `attention_decode_partial_simd_rows`
    /// (the head-512 cases stay serial on both sides).
    @Test(arguments: cases, [false, true])
    func rowsMatchDecodeAttentionExactly(_ c: Case, simd: Bool) throws {
        let ctx = try MetalContext()
        let attention = try Attention(context: ctx)
        attention.longDecodeOverride = false
        attention.decodeSimdOverride = simd
        let lastLength = c.firstSeqLen + c.rows - 1
        let qRow = c.numQHeads * c.headDim
        let kvRow = c.numKVHeads * c.headDim
        var rng = SeedTree(0x5652).key("verify-rows-\(c.testDescription)")
        let qValues = Self.halves(c.rows * qRow, &rng)
        let kValues = Self.halves(lastLength * kvRow, &rng)
        let vValues = Self.halves(lastLength * kvRow, &rng)
        let q = try #require(Fp16Buffer.make(ctx.device, halves: qValues))
        let k = try #require(Fp16Buffer.make(ctx.device, halves: kValues))
        let v = try #require(Fp16Buffer.make(ctx.device, halves: vValues))
        let decodeOut = try #require(Fp16Buffer.make(ctx.device, count: c.rows * qRow))
        let rowsOut = try #require(Fp16Buffer.make(ctx.device, count: c.rows * qRow))
        let scale = Float(1) / Float(c.headDim).squareRoot()
        let rowBytes = qRow * MemoryLayout<Float16>.stride
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for row in 0..<c.rows {
            try attention.encodeFull(
                commandBuffer: cb, q: q, qOffset: row * rowBytes, k: k, v: v,
                out: decodeOut, outOffset: row * rowBytes,
                headDim: UInt32(c.headDim), numQHeads: UInt32(c.numQHeads),
                numKVHeads: UInt32(c.numKVHeads), seqLen: UInt32(c.firstSeqLen + row),
                scale: scale)
        }
        let took = try attention.encodeFullRows(
            commandBuffer: cb, q: q, qRowStrideElements: qRow, k: k, v: v,
            out: rowsOut, outRowStrideElements: qRow,
            headDim: UInt32(c.headDim), numQHeads: UInt32(c.numQHeads),
            numKVHeads: UInt32(c.numKVHeads), firstSeqLen: UInt32(c.firstSeqLen),
            rows: c.rows, scale: scale)
        #expect(took)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let differing = Self.differingRows(decodeOut, rowsOut, rows: c.rows, rowElements: qRow)
        #expect(differing.isEmpty, "rows differing from decode: \(differing)")
        let out = Fp16Buffer.read(rowsOut, count: c.rows * qRow)
        #expect(out.contains { $0 != 0 })
    }

    /// The quantized cache Qwen 3.6 decodes with: same check through the
    /// int8 and int4 loads.
    @Test(arguments: [KVCachePrecision.int8, .int4], [false, true])
    func quantizedCacheRowsMatchDecodeExactly(_ precision: KVCachePrecision, simd: Bool) throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let (firstSeqLen, rows) = (40, 8)
        let lastLength = firstSeqLen + rows - 1
        let qRow = numQHeads * headDim
        let kvRow = numKVHeads * headDim
        var rng = SeedTree(0x5653).key("verify-rows-kv-\(precision.rawValue)")
        let ctx = try MetalContext()
        let cache = try KVCacheManager(
            device: ctx.device, config: config, maxContext: lastLength, precision: precision)
        let quantizer = try KVCacheQuantizer(context: ctx)
        let attention = try Attention(context: ctx)
        attention.longDecodeOverride = false
        attention.decodeSimdOverride = simd
        let qValues = Self.halves(rows * qRow, &rng)
        let kValues = Self.halves(lastLength * kvRow, &rng)
        let vValues = Self.halves(lastLength * kvRow, &rng)
        let q = try #require(Fp16Buffer.make(ctx.device, halves: qValues))
        let k = try #require(Fp16Buffer.make(ctx.device, halves: kValues))
        let v = try #require(Fp16Buffer.make(ctx.device, halves: vValues))
        let decodeOut = try #require(Fp16Buffer.make(ctx.device, count: rows * qRow))
        let rowsOut = try #require(Fp16Buffer.make(ctx.device, count: rows * qRow))
        let keyView = cache.keyView(layer: 3, validTokenCount: lastLength)
        let valueView = cache.valueView(layer: 3, validTokenCount: lastLength)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for (source, view) in [(k, keyView), (v, valueView)] {
            try quantizer.encode(
                commandBuffer: cb, source: source, sourceTokenStrideElements: kvRow,
                destination: view, tokenCount: lastLength, elementCount: kvRow)
        }
        let scale = Float(config.attentionScale)
        let rowBytes = qRow * MemoryLayout<Float16>.stride
        for row in 0..<rows {
            try attention.encodeFull(
                commandBuffer: cb, q: q, qOffset: row * rowBytes,
                k: keyView.buffer, kOffset: keyView.offset,
                v: valueView.buffer, vOffset: valueView.offset,
                out: decodeOut, outOffset: row * rowBytes,
                headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
                numKVHeads: UInt32(numKVHeads), seqLen: UInt32(firstSeqLen + row),
                scale: scale, kvFormat: keyView)
        }
        let took = try attention.encodeFullRows(
            commandBuffer: cb, q: q, qRowStrideElements: qRow,
            k: keyView.buffer, kOffset: keyView.offset,
            v: valueView.buffer, vOffset: valueView.offset,
            out: rowsOut, outRowStrideElements: qRow,
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), firstSeqLen: UInt32(firstSeqLen),
            rows: rows, scale: scale, kvFormat: keyView)
        #expect(took)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let differing = Self.differingRows(decodeOut, rowsOut, rows: rows, rowElements: qRow)
        #expect(differing.isEmpty, "rows differing from decode: \(differing)")
    }

    /// With the long path on, a block that straddles `longDecodeMinKeys` has
    /// rows on the serial pass 1 and rows on the simd one: it declines and
    /// the caller runs `encodeFull` per row.
    @Test func declinesWhereDecodeSwitchesPassInsideTheBlock() throws {
        let ctx = try MetalContext()
        let attention = try Attention(context: ctx)
        attention.longDecodeOverride = true
        attention.simdPartialOverride = true
        attention.decodeSimdOverride = false
        let first = Attention.longDecodeMinKeys - 1
        let scratch = try #require(ctx.device.makeBuffer(length: 16, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let took = try attention.encodeFullRows(
            commandBuffer: cb, q: scratch, qRowStrideElements: 16 * 256,
            k: scratch, v: scratch, out: scratch, outRowStrideElements: 16 * 256,
            headDim: 256, numQHeads: 16, numKVHeads: 2,
            firstSeqLen: UInt32(first), rows: 4)
        #expect(!took)
    }

    /// Past `longDecodeMinKeys` with the long path on, decode takes the simd
    /// pass 1 for every row of the block, and so does the block.
    @Test func simdRowsMatchLongDecodeExactly() throws {
        let ctx = try MetalContext()
        let attention = try Attention(context: ctx)
        attention.longDecodeOverride = true
        attention.simdPartialOverride = true
        attention.decodeSimdOverride = false
        let (headDim, numQHeads, numKVHeads) = (256, 16, 2)
        let (firstSeqLen, rows) = (Attention.longDecodeMinKeys + 5, 3)
        let lastLength = firstSeqLen + rows - 1
        let qRow = numQHeads * headDim
        let kvRow = numKVHeads * headDim
        var rng = SeedTree(0x5654).key("verify-rows-long")
        let q = try #require(Fp16Buffer.make(ctx.device, halves: Self.halves(rows * qRow, &rng)))
        let k = try #require(
            Fp16Buffer.make(ctx.device, halves: Self.halves(lastLength * kvRow, &rng)))
        let v = try #require(
            Fp16Buffer.make(ctx.device, halves: Self.halves(lastLength * kvRow, &rng)))
        let decodeOut = try #require(Fp16Buffer.make(ctx.device, count: rows * qRow))
        let rowsOut = try #require(Fp16Buffer.make(ctx.device, count: rows * qRow))
        let scale = Float(1) / Float(headDim).squareRoot()
        let rowBytes = qRow * MemoryLayout<Float16>.stride
        let cb = try #require(ctx.queue.makeCommandBuffer())
        for row in 0..<rows {
            try attention.encodeFull(
                commandBuffer: cb, q: q, qOffset: row * rowBytes, k: k, v: v,
                out: decodeOut, outOffset: row * rowBytes,
                headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
                numKVHeads: UInt32(numKVHeads), seqLen: UInt32(firstSeqLen + row),
                scale: scale)
        }
        let took = try attention.encodeFullRows(
            commandBuffer: cb, q: q, qRowStrideElements: qRow, k: k, v: v,
            out: rowsOut, outRowStrideElements: qRow,
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), firstSeqLen: UInt32(firstSeqLen),
            rows: rows, scale: scale)
        #expect(took)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let differing = Self.differingRows(decodeOut, rowsOut, rows: rows, rowElements: qRow)
        #expect(differing.isEmpty, "rows differing from decode: \(differing)")
    }
}
