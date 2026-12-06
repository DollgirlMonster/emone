//
//  HeadRowsBench.swift
//  EmoneBench
//
//  The 4-bit GEMV over 1 to 16 inputs at the LM head's and the dense
//  projections' shapes, the ways the runtime can run it: decode's one-input
//  GEMV (one dispatch per input), and the verify block's shared-rows kernels
//  (one and four output rows per simdgroup, the `kr` kernel with K rows per
//  simdgroup and all the inputs in one block, up to eight; `auto`, the
//  runtime's default: `kr` with two rows per simdgroup from 2048 rows up,
//  else one, in blocks of four inputs and a smaller remainder block; and the
//  `kx` kernel, inputs streamed, every input in one block up to sixteen), all
//  constant-folded at the shape. Every output is compared bit for bit with
//  the one-input GEMV, which is what decode runs. The GPU is kept busy for a
//  moment before each shape so its clock has ramped, and each time is the
//  best of three interleaved rounds.
//

import Foundation
import Metal
import Emone

private typealias PSO = MTLComputePipelineState

/// One way of running the GEMV, with its pipeline for each input count.
private struct GEMVRowsVariant {
    enum Kind: Equatable {
        case oneInput
        /// `dequant_int4_gemv_rows_simd` (8 rows a threadgroup) or `_rows4_` (32).
        case rows(perThreadgroup: Int)
        /// `dequant_int4_gemv_kr_simd` with this many rows per simdgroup,
        /// every input in one block.
        case kr(rowsPerSimd: Int)
        /// The same in blocks of `block` inputs, then the remainder as one
        /// smaller block in a second dispatch (pipelines keyed by block
        /// size), as `DequantInt4GEMV.encodeSharedRows` runs it.
        case krBlocks(rowsPerSimd: Int, block: Int)
        /// `dequant_int4_gemv_kx_simd` (inputs streamed) with this many rows
        /// per simdgroup, every input in one block.
        case kx(rowsPerSimd: Int)
    }
    let name: String
    let kind: Kind
    let pipelines: [Int: PSO]

    /// Whether this variant runs `inputs` inputs: the one-input GEMV and the
    /// blocked `kr` any count, the others only the counts they have a
    /// pipeline for (the `rows` and `kr` kernels take at most eight).
    func runs(inputs: Int) -> Bool {
        switch kind {
        case .oneInput, .krBlocks: return true
        case .rows, .kr, .kx: return pipelines[inputs] != nil
        }
    }
}

/// Random weights, scales, biases and inputs at one shape, and an output
/// buffer for `maxInputs` inputs.
private struct GEMVRowsData {
    let m: UInt32
    let n: UInt32
    let weights: MTLBuffer
    let scales: MTLBuffer
    let biases: MTLBuffer
    let x: MTLBuffer
    let y: MTLBuffer
    static let maxInputs = 16

    init(device: MTLDevice, m: UInt32, n: UInt32) throws {
        self.m = m
        self.n = n
        func make(_ bytes: Int) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw BenchHarnessError.metalObjectUnavailable("buffer of \(bytes) bytes")
            }
            return buf
        }
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15 ^ UInt64(m) ^ (UInt64(n) << 32)
        func next() -> UInt64 {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return state
        }
        func unit() -> Float { Float(next() % 20_001) / 10_000 - 1 }
        func bf16(_ value: Float) -> UInt16 {
            UInt16(truncatingIfNeeded: value.bitPattern >> 16)
        }
        let groups = Int(m) * Int(n) / 64
        let weights = try make(Int(m) * Int(n) / 2)
        let words = weights.contents().assumingMemoryBound(to: UInt64.self)
        for i in 0..<(weights.length / 8) { words[i] = next() }
        let scales = try make(groups * 2)
        let biases = try make(groups * 2)
        let s = scales.contents().assumingMemoryBound(to: UInt16.self)
        let b = biases.contents().assumingMemoryBound(to: UInt16.self)
        for g in 0..<groups {
            s[g] = bf16(0.002 + abs(unit()) * 0.01)
            b[g] = bf16(unit() * 0.05)
        }
        let inputs = Self.maxInputs * Int(n)
        let x = try make(inputs * 2)
        let xs = x.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<inputs { xs[i] = Float16(unit() * 2).bitPattern }
        self.weights = weights
        self.scales = scales
        self.biases = biases
        self.x = x
        self.y = try make(Self.maxInputs * Int(m) * 2)
    }

    /// One run of `variant` over `inputs` inputs into `y`.
    func encode(_ enc: MTLComputeCommandEncoder, _ variant: GEMVRowsVariant, inputs: Int) {
        enc.setBuffer(weights, offset: 0, index: 0)
        enc.setBuffer(scales, offset: 0, index: 1)
        enc.setBuffer(biases, offset: 0, index: 2)
        var mm = m
        var nn = n
        enc.setBytes(&mm, length: 4, index: 5)
        enc.setBytes(&nn, length: 4, index: 6)
        let threads = MTLSize(width: 256, height: 1, depth: 1)
        switch variant.kind {
        case .oneInput:
            guard let pipeline = variant.pipelines[1] else { return }
            enc.setComputePipelineState(pipeline)
            for input in 0..<inputs {
                enc.setBuffer(x, offset: input * Int(n) * 2, index: 3)
                enc.setBuffer(y, offset: input * Int(m) * 2, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: (Int(m) + 7) / 8, height: 1, depth: 1),
                    threadsPerThreadgroup: threads)
            }
        case .rows(let perThreadgroup):
            // All the inputs (at most eight) in one y-block.
            encodeBlocks(
                enc, variant.pipelines[inputs], outputRows: perThreadgroup, blocks: 1,
                inputs: inputs)
        case .kr(let rowsPerSimd), .kx(let rowsPerSimd):
            encodeBlocks(
                enc, variant.pipelines[inputs], outputRows: 8 * rowsPerSimd, blocks: 1,
                inputs: inputs)
        case .krBlocks(let rowsPerSimd, let block):
            let remainder = inputs % block
            encodeBlocks(
                enc, variant.pipelines[block], outputRows: 8 * rowsPerSimd,
                first: 0, blocks: inputs / block, inputs: inputs - remainder)
            encodeBlocks(
                enc, variant.pipelines[remainder], outputRows: 8 * rowsPerSimd,
                first: inputs - remainder, blocks: remainder > 0 ? 1 : 0, inputs: remainder)
        }
    }

    /// `inputs` inputs from input `first` as `blocks` y-blocks, one dispatch.
    private func encodeBlocks(
        _ enc: MTLComputeCommandEncoder, _ pipeline: PSO?, outputRows: Int,
        first: Int = 0, blocks: Int, inputs: Int
    ) {
        guard blocks > 0, let pipeline else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(x, offset: first * Int(n) * 2, index: 3)
        enc.setBuffer(y, offset: first * Int(m) * 2, index: 4)
        var count = UInt32(inputs)
        var xStride = n
        var yStride = m
        enc.setBytes(&count, length: 4, index: 7)
        enc.setBytes(&xStride, length: 4, index: 8)
        enc.setBytes(&yStride, length: 4, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: (Int(m) + outputRows - 1) / outputRows, height: blocks, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// GPU seconds per run of `variant` over `inputs`, averaged over
    /// `iterations` runs in one command buffer after one untimed run.
    func time(
        _ queue: MTLCommandQueue, _ variant: GEMVRowsVariant, inputs: Int, iterations: Int
    ) throws -> Double {
        var seconds = 0.0
        for (round, runs) in [(0, 1), (1, iterations)] {
            let cb = try requireCommandBuffer(queue)
            guard let enc = cb.makeComputeCommandEncoder() else {
                throw BenchHarnessError.metalObjectUnavailable("compute encoder")
            }
            for _ in 0..<runs { encode(enc, variant, inputs: inputs) }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            if round == 1 { seconds = (cb.gpuEndTime - cb.gpuStartTime) / Double(runs) }
        }
        return seconds
    }
}

extension EmoneBench {
    private static let gemvRowsInputs = [1, 2, 3, 4, 5, 6, 8, 12, 16]
    private static let gemvRowsRounds = 3

    /// The variants at one shape, every pipeline folded on it.
    private static func gemvRowsVariants(
        context: MetalContext, m: UInt32, n: UInt32
    ) throws -> [GEMVRowsVariant] {
        let folded = [
            MetalFunctionConstant(index: 20, value: .uint32(m)),
            MetalFunctionConstant(index: 21, value: .uint32(n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ]
        func make(_ kernel: String, _ extra: [MetalFunctionConstant] = []) throws -> PSO {
            try context.pipeline(
                kernel, constants: folded + extra, maxTotalThreadsPerThreadgroup: 512)
        }
        func same(_ pipeline: PSO) -> [Int: PSO] {
            Dictionary(
                uniqueKeysWithValues: gemvRowsInputs.filter { $0 <= 8 }.map { ($0, pipeline) })
        }
        func kr(
            rows: Int, inputs: [Int], kernel: String = "dequant_int4_gemv_kr_simd"
        ) throws -> [Int: PSO] {
            var pipelines: [Int: PSO] = [:]
            for count in inputs {
                pipelines[count] = try make(
                    kernel,
                    [
                        MetalFunctionConstant(index: 27, value: .uint32(UInt32(rows))),
                        MetalFunctionConstant(index: 28, value: .uint32(UInt32(count))),
                    ])
            }
            return pipelines
        }
        let one = try make("dequant_int4_gemv_simd")
        let rows1 = try make("dequant_int4_gemv_rows_simd")
        let rows4 = try make("dequant_int4_gemv_rows4_simd")
        var variants = [
            GEMVRowsVariant(name: "one", kind: .oneInput, pipelines: [1: one]),
            GEMVRowsVariant(name: "rows1", kind: .rows(perThreadgroup: 8), pipelines: same(rows1)),
            GEMVRowsVariant(name: "rows4", kind: .rows(perThreadgroup: 32), pipelines: same(rows4)),
        ]
        for k in [1, 2] {
            let pipelines = try kr(rows: k, inputs: gemvRowsInputs.filter { $0 <= 8 })
            variants.append(
                GEMVRowsVariant(name: "kr\(k)", kind: .kr(rowsPerSimd: k), pipelines: pipelines))
        }
        for k in [1, 2] {
            let pipelines = try kr(
                rows: k, inputs: gemvRowsInputs, kernel: "dequant_int4_gemv_kx_simd")
            variants.append(
                GEMVRowsVariant(name: "kx\(k)", kind: .kx(rowsPerSimd: k), pipelines: pipelines))
        }
        let autoRows = m >= 2_048 ? 2 : 1
        let autoPipelines = try kr(rows: autoRows, inputs: [1, 2, 3, 4])
        variants.append(
            GEMVRowsVariant(
                name: "auto", kind: .krBlocks(rowsPerSimd: autoRows, block: 4),
                pipelines: autoPipelines))
        return variants
    }

    /// `EmoneBench head_rows [iterations]`: for each shape, one line per
    /// (variant, inputs) with GPU microseconds per run and per input, weight
    /// GB/s, and whether every output is the one-input GEMV's bits, then the
    /// fastest variant at each input count. Shapes from EMONE_BENCH_SHAPES
    /// ("MxN,MxN"), by default Qwen 3.6's head and dense projections;
    /// EMONE_BENCH_HEAD_SHAPE=qwen38 makes the head 248,320 x 2560.
    static func runHeadRows(iterations: Int, context: MetalContext) throws {
        let environment = ProcessInfo.processInfo.environment
        let headN = environment["EMONE_BENCH_HEAD_SHAPE"] == "qwen38" ? 2560 : 2048
        let spec =
            environment["EMONE_BENCH_SHAPES"]
            ?? "248320x\(headN),8192x2048,4096x2048,2048x4096,512x2048,2048x512"
        let shapes: [(UInt32, UInt32)] = spec.split(separator: ",").compactMap { item in
            let parts = item.split(separator: "x").compactMap { UInt32($0) }
            return parts.count == 2 ? (parts[0], parts[1]) : nil
        }
        for (m, n) in shapes {
            try runGEMVRowsShape(iterations: iterations, context: context, m: m, n: n)
        }
    }

    /// Keeps the GPU on this shape's one-input GEMV over eight inputs for at
    /// least `seconds`, so the timings after it do not start on a clock that
    /// is still ramping (the first variant timed at a small shape read up to
    /// three times slow without it).
    private static func warmGPU(
        _ data: GEMVRowsData, _ queue: MTLCommandQueue, _ one: GEMVRowsVariant, seconds: Double
    ) throws {
        let start = Date()
        while Date().timeIntervalSince(start) < seconds {
            _ = try data.time(queue, one, inputs: GEMVRowsData.maxInputs, iterations: 20)
        }
    }

    private static func runGEMVRowsShape(
        iterations: Int, context: MetalContext, m: UInt32, n: UInt32
    ) throws {
        let data = try GEMVRowsData(device: context.device, m: m, n: n)
        let variants = try gemvRowsVariants(context: context, m: m, n: n)
        let maxInputs = GEMVRowsData.maxInputs
        let rowBytes = Int(m) * 2
        _ = try data.time(context.queue, variants[0], inputs: maxInputs, iterations: 1)
        let reference = Data(bytes: data.y.contents(), count: maxInputs * rowBytes)
        let weightBytes = Double(Int(m) * (Int(n) / 2 + Int(n) / 64 * 4))
        print(
            "gemv_rows shape=\(m)x\(n) iterations=\(iterations) rounds=\(gemvRowsRounds) "
                + "weight_bytes=\(Int(weightBytes))")
        try warmGPU(data, context.queue, variants[0], seconds: 0.5)
        var best: [String: Double] = [:]
        var differing: [String: Int] = [:]
        for round in 0..<gemvRowsRounds {
            for variant in variants {
                for inputs in gemvRowsInputs where variant.runs(inputs: inputs) {
                    let key = "\(variant.name)/\(inputs)"
                    if round == 0 { memset(data.y.contents(), 0, maxInputs * rowBytes) }
                    let seconds = try data.time(
                        context.queue, variant, inputs: inputs, iterations: iterations)
                    best[key] = min(best[key] ?? .infinity, seconds)
                    guard round == 0 else { continue }
                    let produced = Data(bytes: data.y.contents(), count: inputs * rowBytes)
                    differing[key] =
                        (0..<inputs).filter { input in
                            let range = (input * rowBytes)..<((input + 1) * rowBytes)
                            return produced[range] != reference[range]
                        }.count
                }
            }
        }
        for variant in variants {
            for inputs in gemvRowsInputs where variant.runs(inputs: inputs) {
                let key = "\(variant.name)/\(inputs)"
                let seconds = best[key] ?? .infinity
                let rows = differing[key] ?? inputs
                let us = seconds * 1e6
                print(
                    "gemv_rows shape=\(m)x\(n) variant=\(variant.name) inputs=\(inputs) "
                        + "per_run_us=\(String(format: "%.1f", us)) "
                        + "per_input_us=\(String(format: "%.1f", us / Double(inputs))) "
                        + "weight_GBps=\(String(format: "%.1f", weightBytes / seconds / 1e9)) "
                        + "identical=\(rows == 0 ? "yes" : "no(\(rows) rows)")")
            }
        }
        for inputs in gemvRowsInputs {
            var ranked = variants.filter { $0.runs(inputs: inputs) }.map {
                ($0.name, best["\($0.name)/\(inputs)"] ?? .infinity)
            }
            ranked.sort { $0.1 < $1.1 }
            let top = ranked.prefix(3).map { "\($0.0)=\(String(format: "%.1f", $0.1 * 1e6))" }
            print("gemv_rows_best shape=\(m)x\(n) inputs=\(inputs) " + top.joined(separator: " "))
        }
    }
}
