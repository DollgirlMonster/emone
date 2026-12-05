import Foundation
import Metal
import Testing

@testable import Emone

/// `RoutedRowsSharedMoE` reads each picked expert once per call instead of
/// once per row, and is meant to change nothing else: per row its arithmetic
/// is the per-row decode kernels' (`MoE.encodeRoutedRows`). These run both on
/// the same synthetic experts and routing and require the activations and the
/// layer output to be the same bytes.
@Suite struct RoutedRowsSharedMoETests {
    private static let d = 2048
    private static let f = 512
    private static let topK = 8
    private static let groupSize = 64

    /// One expert blob (also `RoutedRowsWideTests`): gate, up ([f, d/2]
    /// nibbles + [f, d/64] bf16 scale and bias each), then down ([d, f/2] +
    /// [d, f/64] scale and bias).
    static func offsets() -> (MoEExpertOffsets, Int) {
        var cursor = 0
        func take(_ bytes: Int) -> UInt32 {
            defer { cursor += (bytes + 15) / 16 * 16 }
            return UInt32(cursor)
        }
        let gateW = take(f * d / 2)
        let gateS = take(f * d / groupSize * 2)
        let gateB = take(f * d / groupSize * 2)
        let upW = take(f * d / 2)
        let upS = take(f * d / groupSize * 2)
        let upB = take(f * d / groupSize * 2)
        let downW = take(d * f / 2)
        let downS = take(d * f / groupSize * 2)
        let downB = take(d * f / groupSize * 2)
        return (
            MoEExpertOffsets(
                gateWOff: gateW, gateSOff: gateS, gateBOff: gateB,
                upWOff: upW, upSOff: upS, upBOff: upB,
                downWOff: downW, downSOff: downS, downBOff: downB),
            cursor
        )
    }

    struct Generator: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private static func bf16(_ value: Float) -> UInt16 { UInt16(value.bitPattern >> 16) }

    /// Fills an expert blob: random nibbles, small random scales and biases.
    static func fillExpert(
        _ base: UnsafeMutableRawPointer, offsets o: MoEExpertOffsets, rng: inout Generator
    ) {
        func nibbles(_ at: UInt32, _ count: Int) {
            let p = (base + Int(at)).bindMemory(to: UInt8.self, capacity: count)
            for i in 0..<count { p[i] = UInt8.random(in: 0...255, using: &rng) }
        }
        func scales(_ at: UInt32, _ count: Int, _ range: ClosedRange<Float>) {
            let p = (base + Int(at)).bindMemory(to: UInt16.self, capacity: count)
            for i in 0..<count { p[i] = bf16(Float.random(in: range, using: &rng)) }
        }
        let gateUpGroups = f * d / groupSize
        let downGroups = d * f / groupSize
        nibbles(o.gateWOff, f * d / 2)
        scales(o.gateSOff, gateUpGroups, 0.001...0.02)
        scales(o.gateBOff, gateUpGroups, -0.1...0.1)
        nibbles(o.upWOff, f * d / 2)
        scales(o.upSOff, gateUpGroups, 0.001...0.02)
        scales(o.upBOff, gateUpGroups, -0.1...0.1)
        nibbles(o.downWOff, d * f / 2)
        scales(o.downSOff, downGroups, 0.001...0.02)
        scales(o.downBOff, downGroups, -0.1...0.1)
    }

    @Test(arguments: [(16, 16), (5, 128), (1, 8), (64, 128)])
    func sharedRowsMatchThePerRowKernelsByteForByte(rows: Int, experts: Int) throws {
        let context = try MetalContext()
        let device = context.device
        let (offsets, stride) = Self.offsets()
        var rng = Generator(state: UInt64(rows * 1000 + experts))

        let blob = try #require(
            device.makeBuffer(length: stride * experts, options: .storageModeShared))
        for e in 0..<experts {
            Self.fillExpert(blob.contents() + e * stride, offsets: offsets, rng: &rng)
        }
        let addresses = (0..<experts).map { blob.gpuAddress + UInt64($0 * stride) }

        // Distinct picks per row; few experts means many rows share each one,
        // and more than `edge` rows of one expert split into several items.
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

        // The per-row kernels, as the resident prefill rows path runs them.
        let moe = try MoE(
            context: context, siluActivation: true,
            specializedD: UInt32(Self.d), specializedF: UInt32(Self.f),
            specializedNumExperts: UInt32(experts))
        let args = try zeros(512 * MoE.routedArgumentPointerStride)
        let log = try zeros(rows * Self.topK * 4)
        let perRowActs = try zeros(actsBytes)
        let perRowY = try zeros(yBytes)
        let first = try #require(context.queue.makeCommandBuffer())
        try moe.encodeResolveResidentExperts(
            commandBuffer: first, topKIndices: pickBuffer, expertAddresses: addressBuffer,
            routedArgBuffer: args, routeLog: log, routeLogOffset: 0,
            topK: UInt32(rows * Self.topK), numExperts: UInt32(experts))
        try moe.encodeRoutedRows(
            commandBuffer: first, routedArgBuffer: args, routedOffsets: offsets,
            x: xBuffer, acts: perRowActs, routingWeights: weightBuffer,
            residual: residualBuffer, y: perRowY,
            rows: rows, d: UInt32(Self.d), f: UInt32(Self.f), allResident: [blob])
        first.commit()
        first.waitUntilCompleted()
        if let error = first.error { throw error }

        // The shared kernels on the same inputs.
        let shared = try RoutedRowsSharedMoE(
            context: context, siluActivation: true, d: Self.d, f: Self.f, topK: Self.topK)
        let sharedActs = try zeros(actsBytes)
        let sharedY = try zeros(yBytes)
        let second = try #require(context.queue.makeCommandBuffer())
        try shared.encode(
            commandBuffer: second, routeIDs: pickBuffer, routeWeights: weightBuffer,
            x: xBuffer, acts: sharedActs, residual: residualBuffer, y: sharedY,
            expertAddresses: addressBuffer, residentBuffers: [blob], offsets: offsets,
            rows: rows, topK: Self.topK, d: Self.d, f: Self.f, numExperts: experts)
        second.commit()
        second.waitUntilCompleted()
        if let error = second.error { throw error }

        #expect(memcmp(perRowActs.contents(), sharedActs.contents(), actsBytes) == 0)
        #expect(memcmp(perRowY.contents(), sharedY.contents(), yBytes) == 0)
        // Not vacuous: the routed mixture moved the output off the residual,
        // and every value is finite.
        let y = UnsafeBufferPointer(
            start: sharedY.contents().bindMemory(to: Float16.self, capacity: rows * Self.d),
            count: rows * Self.d)
        #expect(y.allSatisfy { $0.isFinite })
        #expect(zip(y, residual).contains { $0 != $1 })
    }

    @Test func acceptsOnlyTheShapesItsKernelsCover() {
        #expect(
            RoutedRowsSharedMoE.accepts(
                d: 2048, f: 512, topK: 8, weightBits: 4, numExperts: 256))
        #expect(
            !RoutedRowsSharedMoE.accepts(
                d: 2048, f: 512, topK: 10, weightBits: 4, numExperts: 512))
        #expect(
            !RoutedRowsSharedMoE.accepts(
                d: 2048, f: 512, topK: 8, weightBits: 8, numExperts: 256))
        #expect(
            !RoutedRowsSharedMoE.accepts(
                d: 2048, f: 520, topK: 8, weightBits: 4, numExperts: 256))
    }
}
