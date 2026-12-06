//
//  DrafterGEMMBench.swift
//  EmoneBench
//
//  The DFlash drafter's products at its own shapes over a block's 16 rows:
//  the runtime's skinny kernel against variants of it (64 output columns a
//  threadgroup, fewer K slices, weights packed so each load is contiguous),
//  three ablations that each take one thing away to show what holds it back
//  (`nox`: X is never read; `now`: W comes from cache, not memory; `nomma`:
//  nothing is multiplied), the 16 x 64 tiled kernel and the 4-bit skinny
//  kernel; then the draft head's 4-bit candidates at its widths. A variant
//  that should give the runtime kernel's bits is checked for them, one that
//  cuts K differently for how far it moves. Times are GPU time per dispatch
//  on a serial encoder, as the drafter runs them, best of three rounds after
//  the GPU has warmed. Loads no model.
//

import Foundation
import Metal
import Emone

private typealias PSO = MTLComputePipelineState

private struct DrafterGEMMVariant {
    enum Weights { case bf16, packed, q4 }
    /// What the output is checked against: the runtime kernel's bits, its
    /// values to within rounding, or nothing (an ablation, other weights).
    enum Check { case same, near, none }
    let name: String
    let pipeline: PSO
    let threads: Int
    /// Output columns a threadgroup owns; 0 for the tiled kernel's 16 x 64
    /// tiles.
    let columns: Int
    let weights: Weights
    let check: Check
}

/// Random weights in each format at one `[n, k]` shape, an input of 16 rows
/// and an output.
private struct DrafterGEMMData {
    let n: Int
    let k: Int
    let bf16: MTLBuffer?
    let packed: MTLBuffer?
    let q4: MTLBuffer
    let scales: MTLBuffer
    let biases: MTLBuffer
    let x: MTLBuffer
    let y: MTLBuffer
    static let rows = 16

    init(device: MTLDevice, n: Int, k: Int, withBF16: Bool) throws {
        self.n = n
        self.k = k
        func make(_ bytes: Int) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: max(16, bytes), options: .storageModeShared)
            else { throw BenchHarnessError.metalObjectUnavailable("buffer of \(bytes) bytes") }
            return buf
        }
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15 ^ UInt64(n) ^ (UInt64(k) << 32)
        func next() -> UInt64 {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return state
        }
        func unit() -> Float { Float(next() % 20_001) / 10_000 - 1 }
        func bf16Bits(_ value: Float) -> UInt16 {
            UInt16(truncatingIfNeeded: value.bitPattern >> 16)
        }
        if withBF16 {
            let weights = try make(n * k * 2)
            let bits = weights.contents().bindMemory(to: UInt16.self, capacity: n * k)
            for i in 0..<(n * k) { bits[i] = bf16Bits(unit() * 0.05) }
            let packed = try make(n * k * 2)
            DFlashSkinnyLayout.pack(
                bits, n: n, k: k,
                into: packed.contents().bindMemory(to: UInt16.self, capacity: n * k))
            self.bf16 = weights
            self.packed = packed
        } else {
            self.bf16 = nil
            self.packed = nil
        }
        q4 = try make(n * k / 2)
        let words = q4.contents().bindMemory(to: UInt64.self, capacity: n * k / 16)
        for i in 0..<(n * k / 16) { words[i] = next() }
        let groups = n * k / 64
        scales = try make(groups * 2)
        biases = try make(groups * 2)
        let s = scales.contents().bindMemory(to: UInt16.self, capacity: groups)
        let b = biases.contents().bindMemory(to: UInt16.self, capacity: groups)
        for g in 0..<groups {
            s[g] = bf16Bits(0.002 + abs(unit()) * 0.01)
            b[g] = bf16Bits(unit() * 0.05)
        }
        x = try make(Self.rows * k * 2)
        let xs = x.contents().bindMemory(to: UInt16.self, capacity: Self.rows * k)
        for i in 0..<(Self.rows * k) { xs[i] = Float16(unit() * 2).bitPattern }
        y = try make(Self.rows * n * 2)
    }

    var outputBytes: Int { Self.rows * n * 2 }

    func output() -> [Float] {
        let halves = y.contents().bindMemory(to: Float16.self, capacity: Self.rows * n)
        return (0..<(Self.rows * n)).map { Float(halves[$0]) }
    }

    /// One run of a skinny-family `variant` (or the tiled kernel).
    func encode(_ enc: MTLComputeCommandEncoder, _ variant: DrafterGEMMVariant) {
        enc.setComputePipelineState(variant.pipeline)
        switch variant.weights {
        case .bf16: enc.setBuffer(bf16, offset: 0, index: 0)
        case .packed: enc.setBuffer(packed, offset: 0, index: 0)
        case .q4:
            enc.setBuffer(q4, offset: 0, index: 0)
            enc.setBuffer(scales, offset: 0, index: 10)
            enc.setBuffer(biases, offset: 0, index: 11)
        }
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(y, offset: 0, index: 2)
        enc.setBuffer(y, offset: 0, index: 3)
        var p = (UInt32(n), UInt32(k), UInt32(Self.rows), UInt32(k), UInt32(n), UInt32(0))
        enc.setBytes(&p.0, length: 4, index: 4)
        enc.setBytes(&p.1, length: 4, index: 5)
        enc.setBytes(&p.2, length: 4, index: 6)
        enc.setBytes(&p.3, length: 4, index: 7)
        enc.setBytes(&p.4, length: 4, index: 8)
        enc.setBytes(&p.5, length: 4, index: 9)
        let grid =
            variant.columns == 0
            ? MTLSize(width: (n + 63) / 64, height: 1, depth: 1)
            : MTLSize(width: n / variant.columns, height: 1, depth: 1)
        enc.dispatchThreadgroups(
            grid, threadsPerThreadgroup: MTLSize(width: variant.threads, height: 1, depth: 1))
    }

    /// One run of the prefill's 16 x 64 QMM over the 4-bit weights, as the
    /// draft head runs it (`encodeDraftHead16`).
    func encodeQMM16(_ enc: MTLComputeCommandEncoder, _ pipeline: PSO) {
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(y, offset: 0, index: 1)
        enc.setBuffer(q4, offset: 0, index: 2)
        var m = UInt32(Self.rows)
        enc.setBytes(&m, length: 4, index: 3)
        var params: [UInt32] = [UInt32(n), UInt32(k), 0, 0, 0, 0, 0, 0, 64]
        enc.setBytes(&params, length: params.count * 4, index: 4)
        enc.setBuffer(scales, offset: 0, index: 5)
        enc.setBuffer(biases, offset: 0, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: n / 64, height: (Self.rows + 15) / 16, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

/// GPU seconds per run of `encode`, averaged over `iterations` runs in one
/// command buffer after one untimed run.
private func drafterGPUSeconds(
    _ queue: MTLCommandQueue, iterations: Int, _ encode: (MTLComputeCommandEncoder) -> Void
) throws -> Double {
    var seconds = 0.0
    for (round, runs) in [(0, 1), (1, iterations)] {
        let cb = try requireCommandBuffer(queue)
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw BenchHarnessError.metalObjectUnavailable("compute encoder")
        }
        for _ in 0..<runs { encode(enc) }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        if round == 1 { seconds = (cb.gpuEndTime - cb.gpuStartTime) / Double(runs) }
    }
    return seconds
}

extension EmoneBench {
    private static let drafterRounds = 3

    /// The skinny family's variants that take an `[n, k]` product.
    private static func drafterVariants(
        library: MTLLibrary, device: MTLDevice, n: Int, k: Int
    ) throws -> [DrafterGEMMVariant] {
        func make(_ name: String) throws -> PSO? {
            guard let function = library.makeFunction(name: name) else {
                print("drafter_gemm missing_kernel=\(name)")
                return nil
            }
            return try device.makeComputePipelineState(function: function)
        }
        typealias Spec = (
            name: String, kernel: String, threads: Int, columns: Int,
            weights: DrafterGEMMVariant.Weights, check: DrafterGEMMVariant.Check
        )
        let specs: [Spec] = [
            ("prod", "dflash_gemm_bf16_skinny", 256, 32, .bf16, .same),
            ("4x8", "dflash_skinny_4x8", 256, 32, .bf16, .same),
            ("4x8_packed", "dflash_skinny_4x8_packed", 256, 32, .packed, .same),
            ("4x4", "dflash_skinny_4x4", 128, 32, .bf16, .near),
            ("4x4_packed", "dflash_skinny_4x4_packed", 128, 32, .packed, .near),
            ("4x2", "dflash_skinny_4x2", 64, 32, .bf16, .near),
            ("8x4", "dflash_skinny_8x4", 128, 64, .bf16, .near),
            ("8x4_packed", "dflash_skinny_8x4_packed", 128, 64, .packed, .near),
            ("nox", "dflash_skinny_4x8_nox", 256, 32, .bf16, .none),
            ("now", "dflash_skinny_4x8_now", 256, 32, .bf16, .none),
            ("nomma", "dflash_skinny_4x8_nomma", 256, 32, .bf16, .none),
            ("tiled", "dflash_gemm_bf16", 128, 0, .bf16, .near),
            ("q4", "dflash_gemm_q4_skinny", 256, 32, .q4, .none),
        ]
        var variants: [DrafterGEMMVariant] = []
        for spec in specs {
            if spec.columns > 0, n % spec.columns != 0 { continue }
            if spec.weights == .q4, k % 64 != 0 { continue }
            guard let pipeline = try make(spec.kernel) else { continue }
            guard pipeline.maxTotalThreadsPerThreadgroup >= spec.threads else {
                print(
                    "drafter_gemm skipped=\(spec.name) max_threads="
                        + "\(pipeline.maxTotalThreadsPerThreadgroup)")
                continue
            }
            variants.append(
                DrafterGEMMVariant(
                    name: spec.name, pipeline: pipeline, threads: spec.threads,
                    columns: spec.columns, weights: spec.weights, check: spec.check))
        }
        return variants
    }

    /// `EmoneBench drafter_gemm [iterations]`: one line per (shape, variant)
    /// with GPU microseconds per product, weight GB/s and the check, the
    /// fastest three per shape, each variant's estimate of a pass's block
    /// products (six layers of q, k, v, o, gate, up and down, and the same
    /// with q|k|v and gate|up each one product), then the head's candidates.
    /// Shapes (N x K) from EMONE_BENCH_SHAPES, head shapes from
    /// EMONE_BENCH_HEAD_SHAPES.
    static func runDrafterGEMM(iterations: Int, context: MetalContext) throws {
        let environment = ProcessInfo.processInfo.environment
        func parse(_ spec: String) -> [(Int, Int)] {
            spec.split(separator: ",").compactMap { item in
                let parts = item.split(separator: "x").compactMap { Int($0) }
                return parts.count == 2 ? (parts[0], parts[1]) : nil
            }
        }
        let shapes = parse(
            environment["EMONE_BENCH_SHAPES"]
                ?? "4096x2048,1024x2048,2048x4096,6144x2048,2048x6144,2048x10240,12288x2048")
        let heads = parse(environment["EMONE_BENCH_HEAD_SHAPES"] ?? "131072x2048,65536x2048")
        let device = context.device
        let library = try MetalContext.moduleLibrary(device: device, module: "speculative")
        var times: [String: [String: Double]] = [:]
        for (n, k) in shapes {
            let variants = try drafterVariants(library: library, device: device, n: n, k: k)
            times["\(n)x\(k)"] = try runDrafterShape(
                n: n, k: k, variants: variants, iterations: iterations, context: context)
        }
        printPassEstimates(times)
        for (n, k) in heads {
            try runDrafterHead(
                n: n, k: k, library: library, iterations: iterations, context: context)
        }
    }

    private static func runDrafterShape(
        n: Int, k: Int, variants: [DrafterGEMMVariant], iterations: Int, context: MetalContext
    ) throws -> [String: Double] {
        guard let prod = variants.first(where: { $0.name == "prod" }) else { return [:] }
        let data = try DrafterGEMMData(device: context.device, n: n, k: k, withBF16: true)
        let queue = context.queue
        _ = try drafterGPUSeconds(queue, iterations: 1) { data.encode($0, prod) }
        let reference = data.output()
        let referenceBytes = Data(bytes: data.y.contents(), count: data.outputBytes)
        let scale = reference.reduce(0) { max($0, abs($1)) }
        let start = Date()
        while Date().timeIntervalSince(start) < 0.5 {
            _ = try drafterGPUSeconds(queue, iterations: 20) { data.encode($0, prod) }
        }
        var best: [String: Double] = [:]
        var verdict: [String: String] = [:]
        for round in 0..<drafterRounds {
            for variant in variants {
                if round == 0 { memset(data.y.contents(), 0, data.outputBytes) }
                let seconds = try drafterGPUSeconds(queue, iterations: iterations) {
                    data.encode($0, variant)
                }
                best[variant.name] = min(best[variant.name] ?? .infinity, seconds)
                guard round == 0 else { continue }
                switch variant.check {
                case .none: verdict[variant.name] = "n/a"
                case .same:
                    let produced = Data(bytes: data.y.contents(), count: data.outputBytes)
                    let same = produced == referenceBytes
                    verdict[variant.name] = same ? "identical" : "DIFFERENT"
                case .near:
                    let out = data.output()
                    let diff = zip(out, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                    verdict[variant.name] = String(format: "maxdiff=%.2e_of_%.2e", diff, scale)
                }
            }
        }
        let weightBytes: [DrafterGEMMVariant.Weights: Double] = [
            .bf16: Double(n * k * 2), .packed: Double(n * k * 2),
            .q4: Double(n * k / 2 + n * k / 64 * 4),
        ]
        for variant in variants {
            let seconds = best[variant.name] ?? .infinity
            let rate = (weightBytes[variant.weights] ?? 0) / seconds / 1e9
            print(
                "drafter_gemm shape=\(n)x\(k) rows=\(DrafterGEMMData.rows) variant=\(variant.name) "
                    + "us=\(String(format: "%.1f", seconds * 1e6)) "
                    + "weight_GBps=\(String(format: "%.1f", rate)) "
                    + "check=\(verdict[variant.name] ?? "?")")
        }
        let ranked = best.sorted { $0.value < $1.value }.prefix(3)
        print(
            "drafter_gemm_best shape=\(n)x\(k) "
                + ranked.map { "\($0.key)=\(String(format: "%.1f", $0.value * 1e6))" }
                .joined(separator: " "))
        return best
    }

    /// Each variant's block products per pass, from the shapes' times: as the
    /// drafter runs them, and with q|k|v and gate|up each one product.
    private static func printPassEstimates(_ times: [String: [String: Double]]) {
        let separate: [(String, Double)] = [
            ("4096x2048", 1), ("1024x2048", 2), ("2048x4096", 1), ("6144x2048", 2),
            ("2048x6144", 1),
        ]
        let fused: [(String, Double)] = [
            ("6144x2048", 1), ("2048x4096", 1), ("12288x2048", 1), ("2048x6144", 1),
        ]
        let names = Set(times.values.flatMap { $0.keys }).sorted()
        for name in names {
            func total(_ plan: [(String, Double)]) -> String {
                var sum = 0.0
                for (shape, count) in plan {
                    guard let seconds = times[shape]?[name] else { return "n/a" }
                    sum += seconds * count
                }
                return String(format: "%.2f", 6 * sum * 1e3)
            }
            print(
                "drafter_gemm_pass variant=\(name) block_ms=\(total(separate)) "
                    + "fused_block_ms=\(total(fused))")
        }
    }

    /// The draft head's candidates at `[n, k]` (4-bit): the prefill's 16 x 64
    /// QMM the drafter runs now, and the 4-bit skinny product.
    private static func runDrafterHead(
        n: Int, k: Int, library: MTLLibrary, iterations: Int, context: MetalContext
    ) throws {
        let data = try DrafterGEMMData(device: context.device, n: n, k: k, withBF16: false)
        let queue = context.queue
        let qmm = try context.pipeline(
            "prefill_dense_qmm_16x64",
            constants: [MetalFunctionConstant(index: 78, value: .uint32(4))])
        guard let function = library.makeFunction(name: "dflash_gemm_q4_skinny") else {
            throw BenchHarnessError.metalObjectUnavailable("dflash_gemm_q4_skinny")
        }
        let skinny = DrafterGEMMVariant(
            name: "q4", pipeline: try context.device.makeComputePipelineState(function: function),
            threads: 256, columns: 32, weights: .q4, check: .none)
        _ = try drafterGPUSeconds(queue, iterations: 1) { data.encodeQMM16($0, qmm) }
        let reference = data.output()
        let scale = reference.reduce(0) { max($0, abs($1)) }
        let start = Date()
        while Date().timeIntervalSince(start) < 0.5 {
            _ = try drafterGPUSeconds(queue, iterations: 5) { data.encodeQMM16($0, qmm) }
        }
        var qmmBest = Double.infinity
        var skinnyBest = Double.infinity
        var diff: Float = 0
        for round in 0..<drafterRounds {
            let qmmSeconds = try drafterGPUSeconds(queue, iterations: iterations) {
                data.encodeQMM16($0, qmm)
            }
            qmmBest = min(qmmBest, qmmSeconds)
            let skinnySeconds = try drafterGPUSeconds(queue, iterations: iterations) {
                data.encode($0, skinny)
            }
            skinnyBest = min(skinnyBest, skinnySeconds)
            if round == 0 {
                diff = zip(data.output(), reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            }
        }
        let bytes = Double(n * k / 2 + n * k / 64 * 4)
        for (name, seconds) in [("qmm16x64", qmmBest), ("q4_skinny", skinnyBest)] {
            print(
                "drafter_head shape=\(n)x\(k) rows=\(DrafterGEMMData.rows) variant=\(name) "
                    + "us=\(String(format: "%.1f", seconds * 1e6)) "
                    + "weight_GBps=\(String(format: "%.1f", bytes / seconds / 1e9))")
        }
        print(
            "drafter_head shape=\(n)x\(k) q4_skinny_vs_qmm16x64 "
                + String(format: "maxdiff=%.2e_of_%.2e", diff, scale))
    }
}
