//
//  HeadRowsBench.swift
//  EmoneBench
//
//  The 4-bit LM head over 1 to 8 inputs, the ways the runtime runs it:
//  decode's one-input GEMV (one dispatch per input) and the verify block's
//  shared-rows kernels (one and four output rows per simdgroup), each
//  generic and constant-folded at the head shape. Every output is compared
//  bit for bit with the generic one-input GEMV, which is what the logits
//  head ran before the fold.
//

import Foundation
import Metal
import Emone

/// One way of running the head.
private struct HeadRowsVariant {
    enum Kind { case oneInput, rows1, rows4 }
    let name: String
    let kind: Kind
    let pipeline: MTLComputePipelineState
}

/// Random weights, scales, biases and inputs at the head shape, and an
/// output buffer for eight inputs.
private struct HeadRowsData {
    let m: UInt32
    let n: UInt32
    let weights: MTLBuffer
    let scales: MTLBuffer
    let biases: MTLBuffer
    let x: MTLBuffer
    let y: MTLBuffer
    static let maxInputs = 8

    init(device: MTLDevice, m: UInt32, n: UInt32) throws {
        self.m = m
        self.n = n
        func make(_ bytes: Int) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw BenchHarnessError.metalObjectUnavailable("buffer of \(bytes) bytes")
            }
            return buf
        }
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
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
    func encode(_ enc: MTLComputeCommandEncoder, _ variant: HeadRowsVariant, inputs: Int) {
        enc.setComputePipelineState(variant.pipeline)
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
            for input in 0..<inputs {
                enc.setBuffer(x, offset: input * Int(n) * 2, index: 3)
                enc.setBuffer(y, offset: input * Int(m) * 2, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: (Int(m) + 7) / 8, height: 1, depth: 1),
                    threadsPerThreadgroup: threads)
            }
        case .rows1, .rows4:
            enc.setBuffer(x, offset: 0, index: 3)
            enc.setBuffer(y, offset: 0, index: 4)
            var count = UInt32(inputs)
            var xStride = n
            var yStride = m
            enc.setBytes(&count, length: 4, index: 7)
            enc.setBytes(&xStride, length: 4, index: 8)
            enc.setBytes(&yStride, length: 4, index: 9)
            let rowsPerGroup = variant.kind == .rows4 ? 32 : 8
            enc.dispatchThreadgroups(
                MTLSize(
                    width: (Int(m) + rowsPerGroup - 1) / rowsPerGroup,
                    height: (inputs + Self.maxInputs - 1) / Self.maxInputs, depth: 1),
                threadsPerThreadgroup: threads)
        }
    }

    /// GPU seconds per run of `variant` over `inputs`, averaged over
    /// `iterations` runs in one command buffer after one untimed run.
    func time(
        _ queue: MTLCommandQueue, _ variant: HeadRowsVariant, inputs: Int, iterations: Int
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
    /// `EmoneBench head_rows [iterations]`: one line per (variant, inputs)
    /// with GPU microseconds per run, per input, weight GB/s, the pipeline's
    /// thread limit (a register-pressure hint) and whether every output is
    /// the generic one-input GEMV's bits. EMONE_BENCH_HEAD_SHAPE=qwen38 takes
    /// 248,320 x 2560.
    static func runHeadRows(iterations: Int, context: MetalContext) throws {
        let qwen38 = ProcessInfo.processInfo.environment["EMONE_BENCH_HEAD_SHAPE"] == "qwen38"
        let m: UInt32 = 248_320
        let n: UInt32 = qwen38 ? 2560 : 2048
        let data = try HeadRowsData(device: context.device, m: m, n: n)
        let folded = [
            MetalFunctionConstant(index: 20, value: .uint32(m)),
            MetalFunctionConstant(index: 21, value: .uint32(n)),
            MetalFunctionConstant(index: 22, value: .bool(true)),
        ]
        var variants: [HeadRowsVariant] = []
        let kernels: [(String, String, HeadRowsVariant.Kind)] = [
            ("one", "dequant_int4_gemv_simd", .oneInput),
            ("rows1", "dequant_int4_gemv_rows_simd", .rows1),
            ("rows4", "dequant_int4_gemv_rows4_simd", .rows4),
        ]
        for (label, kernel, kind) in kernels {
            for fold in [false, true] {
                let pipeline = try context.pipeline(
                    kernel, constants: fold ? folded : [], maxTotalThreadsPerThreadgroup: 512)
                let name = "\(label)_\(fold ? "folded" : "generic")"
                variants.append(HeadRowsVariant(name: name, kind: kind, pipeline: pipeline))
            }
        }
        let yBytes = HeadRowsData.maxInputs * Int(m) * 2
        _ = try data.time(
            context.queue, variants[0], inputs: HeadRowsData.maxInputs, iterations: 1)
        let reference = Data(bytes: data.y.contents(), count: yBytes)
        let weightBytes = Double(Int(m) * (Int(n) / 2 + Int(n) / 64 * 4))
        print("head_rows m=\(m) n=\(n) iterations=\(iterations) weight_bytes=\(Int(weightBytes))")
        for variant in variants {
            for inputs in [1, 2, 3, 4, 6, 8] {
                memset(data.y.contents(), 0, yBytes)
                let seconds = try data.time(
                    context.queue, variant, inputs: inputs, iterations: iterations)
                let rowBytes = Int(m) * 2
                let produced = Data(bytes: data.y.contents(), count: inputs * rowBytes)
                let rowsDiffering = (0..<inputs).filter { input in
                    let range = (input * rowBytes)..<((input + 1) * rowBytes)
                    return produced[range] != reference[range]
                }.count
                let us = seconds * 1e6
                print(
                    "head_rows variant=\(variant.name) inputs=\(inputs) "
                        + "per_run_us=\(String(format: "%.1f", us)) "
                        + "per_input_us=\(String(format: "%.1f", us / Double(inputs))) "
                        + "weight_GBps=\(String(format: "%.1f", weightBytes / seconds / 1e9)) "
                        + "max_threads=\(variant.pipeline.maxTotalThreadsPerThreadgroup) "
                        + "identical=\(rowsDiffering == 0 ? "yes" : "no(\(rowsDiffering) rows)")")
            }
        }
    }
}
