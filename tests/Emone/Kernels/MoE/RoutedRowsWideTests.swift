import Foundation
import Metal
import Testing

@testable import Emone

/// `MoE.encodeRoutedRows(wide: true)` runs a verify block's routed experts
/// with four gate/up rows per simdgroup and eight down rows per threadgroup,
/// sharing the activation loads between them. It is meant to change nothing
/// else: the per-row kernels it replaces are decode's arithmetic, so the
/// activations and the layer output have to be the same bytes.
@Suite struct RoutedRowsWideTests {
    private static let d = 2048
    private static let f = 512
    private static let topK = 8

    /// `specialized` builds the MoE for this shape (the folded-constant
    /// pipelines Qwen 3.6 decodes with); otherwise for another one, so the
    /// generic pipelines run.
    @Test(arguments: [
        (1, 256, true), (4, 256, true), (16, 64, true), (64, 16, true), (5, 256, false),
    ])
    func wideRowsMatchThePerRowKernelsByteForByte(
        rows: Int, experts: Int, specialized: Bool
    ) throws {
        let context = try MetalContext()
        let device = context.device
        let (offsets, stride) = RoutedRowsSharedMoETests.offsets()
        var rng = RoutedRowsSharedMoETests.Generator(state: UInt64(rows * 7_919 + experts))

        let blob = try #require(
            device.makeBuffer(length: stride * experts, options: .storageModeShared))
        for e in 0..<experts {
            RoutedRowsSharedMoETests.fillExpert(
                blob.contents() + e * stride, offsets: offsets, rng: &rng)
        }
        let addresses = (0..<experts).map { blob.gpuAddress + UInt64($0 * stride) }
        var picks: [UInt32] = []
        for _ in 0..<rows {
            var row = Array(0..<UInt32(experts))
            row.shuffle(using: &rng)
            picks += row.prefix(Self.topK)
        }
        let weights = (0..<rows * Self.topK).map { _ in
            Float16(Float.random(in: 0.01...0.3, using: &rng))
        }
        let x = (0..<rows * Self.d).map { _ in Float16(Float.random(in: -1...1, using: &rng)) }
        let residual = (0..<rows * Self.d).map { _ in
            Float16(Float.random(in: -0.5...0.5, using: &rng))
        }

        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try values.withUnsafeBytes { bytes in
                let base = try #require(bytes.baseAddress)
                return try #require(
                    device.makeBuffer(
                        bytes: base, length: bytes.count, options: .storageModeShared))
            }
        }
        func zeros(_ bytes: Int) throws -> MTLBuffer {
            let made = try #require(device.makeBuffer(length: bytes, options: .storageModeShared))
            memset(made.contents(), 0, bytes)
            return made
        }
        let half = MemoryLayout<Float16>.stride
        let pickBuffer = try buffer(picks)
        let weightBuffer = try buffer(weights)
        let xBuffer = try buffer(x)
        let residualBuffer = try buffer(residual)
        let addressBuffer = try buffer(addresses)
        let actsBytes = rows * Self.topK * Self.f * half
        let yBytes = rows * Self.d * half

        let moe = try MoE(
            context: context, siluActivation: true,
            specializedD: UInt32(specialized ? Self.d : 2_816),
            specializedF: UInt32(specialized ? Self.f : 704),
            specializedNumExperts: UInt32(experts))
        let args = try zeros(512 * MoE.routedArgumentPointerStride)
        let log = try zeros(rows * Self.topK * 4)
        let cb = try #require(context.queue.makeCommandBuffer())
        try moe.encodeResolveResidentExperts(
            commandBuffer: cb, topKIndices: pickBuffer, expertAddresses: addressBuffer,
            routedArgBuffer: args, routeLog: log, routeLogOffset: 0,
            topK: UInt32(rows * Self.topK), numExperts: UInt32(experts))
        var outputs: [(acts: MTLBuffer, y: MTLBuffer)] = []
        for wide in [false, true] {
            let acts = try zeros(actsBytes)
            let y = try zeros(yBytes)
            try moe.encodeRoutedRows(
                commandBuffer: cb, routedArgBuffer: args, routedOffsets: offsets,
                x: xBuffer, acts: acts, routingWeights: weightBuffer,
                residual: residualBuffer, y: y,
                rows: rows, d: UInt32(Self.d), f: UInt32(Self.f), allResident: [blob],
                wide: wide)
            outputs.append((acts, y))
        }
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }

        let (narrow, wide) = (outputs[0], outputs[1])
        #expect(memcmp(narrow.acts.contents(), wide.acts.contents(), actsBytes) == 0, "acts")
        #expect(memcmp(narrow.y.contents(), wide.y.contents(), yBytes) == 0, "y")
        // Not vacuous: the mixture moved the output off the residual, finitely.
        let y = UnsafeBufferPointer(
            start: wide.y.contents().bindMemory(to: Float16.self, capacity: rows * Self.d),
            count: rows * Self.d)
        #expect(y.allSatisfy { $0.isFinite })
        #expect(zip(y, residual).contains { $0 != $1 })
    }
}
