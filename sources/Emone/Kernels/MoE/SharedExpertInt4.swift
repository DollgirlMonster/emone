import Foundation
import Metal

public enum SharedExpertError: Error, CustomStringConvertible {
    case unsupportedWeightBits(Int)
    case dimensionMismatch(String)
    case scratchTooSmall(String)

    public var description: String {
        switch self {
        case .unsupportedWeightBits(let bits):
            return "SharedExpert unsupported weight bits: \(bits)"
        case .dimensionMismatch(let detail):
            return "SharedExpert dimension mismatch: \(detail)"
        case .scratchTooSmall(let detail):
            return "SharedExpert scratch too small: \(detail)"
        }
    }
}

public final class SharedExpertInt4 {
    private let int4: DequantInt4GEMV
    private let geluMulPSO: MTLComputePipelineState

    public init(context: MetalContext, siluActivation: Bool = false) throws {
        self.int4 = try DequantInt4GEMV(context: context)
        self.geluMulPSO = try context.pipeline(
            siluActivation ? "silu_mul_fp16" : "gelu_mul_fp16")
    }

    public func encode(
        commandBuffer cb: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        gate: SharedExpertProjection,
        up: SharedExpertProjection,
        down: SharedExpertProjection,
        y: MTLBuffer, yOffset: Int = 0,
        scratchGate: MTLBuffer, scratchGateOffset: Int = 0,
        scratchUp: MTLBuffer, scratchUpOffset: Int = 0,
        scratchAct: MTLBuffer, scratchActOffset: Int = 0
    ) throws {
        guard gate.rows == up.rows, gate.cols == up.cols,
            down.rows == gate.cols, down.cols == gate.rows
        else {
            throw SharedExpertError.dimensionMismatch(
                "gate=(\(gate.rows),\(gate.cols)) up=(\(up.rows),\(up.cols)) down=(\(down.rows),\(down.cols))"
            )
        }
        let intermediate = Int(gate.rows)
        let required = intermediate * MemoryLayout<Float16>.stride
        guard scratchGateOffset >= 0, scratchGateOffset + required <= scratchGate.length,
            scratchUpOffset >= 0, scratchUpOffset + required <= scratchUp.length,
            scratchActOffset >= 0, scratchActOffset + required <= scratchAct.length
        else {
            throw SharedExpertError.scratchTooSmall(
                "need \(required) bytes per intermediate buffer")
        }
        let inputBytes = Int(gate.cols) * MemoryLayout<Float16>.stride
        let outputBytes = Int(down.rows) * MemoryLayout<Float16>.stride
        guard xOffset >= 0, xOffset + inputBytes <= x.length else {
            throw SharedExpertError.scratchTooSmall("input range exceeds x buffer")
        }
        guard yOffset >= 0, yOffset + outputBytes <= y.length else {
            throw SharedExpertError.scratchTooSmall("output range exceeds y buffer")
        }

        try int4.encode(
            commandBuffer: cb,
            weights: gate.weights, weightsOffset: gate.weightsOffset,
            scales: gate.scales, scalesOffset: gate.scalesOffset,
            biases: gate.biases, biasesOffset: gate.biasesOffset,
            x: x, xOffset: xOffset,
            y: scratchGate, yOffset: scratchGateOffset,
            m: gate.rows, n: gate.cols)
        try int4.encode(
            commandBuffer: cb,
            weights: up.weights, weightsOffset: up.weightsOffset,
            scales: up.scales, scalesOffset: up.scalesOffset,
            biases: up.biases, biasesOffset: up.biasesOffset,
            x: x, xOffset: xOffset,
            y: scratchUp, yOffset: scratchUpOffset,
            m: up.rows, n: up.cols)

        guard let encoder = cb.timedComputeEncoder() else {
            throw SharedExpertError.dimensionMismatch("encoder alloc failed")
        }
        encoder.setComputePipelineState(geluMulPSO)
        encoder.setBuffer(scratchGate, offset: scratchGateOffset, index: 0)
        encoder.setBuffer(scratchUp, offset: scratchUpOffset, index: 1)
        encoder.setBuffer(scratchAct, offset: scratchActOffset, index: 2)
        var count = UInt32(intermediate)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
        let width = min(geluMulPSO.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: intermediate, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.releaseEncoder()

        try int4.encode(
            commandBuffer: cb,
            weights: down.weights, weightsOffset: down.weightsOffset,
            scales: down.scales, scalesOffset: down.scalesOffset,
            biases: down.biases, biasesOffset: down.biasesOffset,
            x: scratchAct, xOffset: scratchActOffset,
            y: y, yOffset: yOffset,
            m: down.rows, n: down.cols)
    }

    /// `encode` for `rows` inputs at once (a verify pass), each projection on
    /// `DequantInt4GEMV.encodeSharedRows` with the same pipelines `encode`
    /// uses, and the activation over all the rows in one dispatch of the same
    /// element-wise kernel: every output row is the bits `encode` writes for
    /// that input alone. Row r reads x at `r * xStrideElements` and writes y at
    /// `r * yStrideElements`; each scratch holds `rows` intermediate rows.
    /// Returns false, encoding nothing, when the operands do not fit it.
    public func encodeRows(
        commandBuffer cb: MTLCommandBuffer,
        x: MTLBuffer, xStrideElements: Int,
        gate: SharedExpertProjection,
        up: SharedExpertProjection,
        down: SharedExpertProjection,
        y: MTLBuffer, yStrideElements: Int,
        scratchGate: MTLBuffer, scratchUp: MTLBuffer, scratchAct: MTLBuffer,
        rows: Int
    ) throws -> Bool {
        let half = MemoryLayout<Float16>.stride
        let intermediate = Int(gate.rows)
        let chunkBytes = rows * intermediate * half
        let group = UInt32(Quantization.groupSize)
        let projections = [gate, up, down]
        guard rows > 0, gate.rows == up.rows, gate.cols == up.cols,
            down.rows == gate.cols, down.cols == gate.rows,
            projections.allSatisfy({ $0.cols % group == 0 && $0.weightsOffset % 2 == 0 }),
            (xStrideElements * half) % 8 == 0, (intermediate * half) % 8 == 0,
            xStrideElements >= Int(gate.cols), yStrideElements >= Int(down.rows),
            scratchGate.length >= chunkBytes, scratchUp.length >= chunkBytes,
            scratchAct.length >= chunkBytes,
            x.length >= ((rows - 1) * xStrideElements + Int(gate.cols)) * half,
            y.length >= ((rows - 1) * yStrideElements + Int(down.rows)) * half
        else { return false }
        func project(
            _ p: SharedExpertProjection, _ input: MTLBuffer, _ inputStride: Int,
            _ output: MTLBuffer, _ outputStride: Int
        ) throws {
            let encoded = try int4.encodeSharedRows(
                commandBuffer: cb,
                weights: p.weights, weightsOffset: p.weightsOffset,
                scales: p.scales, scalesOffset: p.scalesOffset,
                biases: p.biases, biasesOffset: p.biasesOffset,
                x: input, y: output,
                rows: GEMVRows(
                    xOffset: 0, xRowStride: inputStride * half,
                    yOffset: 0, yRowStride: outputStride * half, count: rows),
                m: p.rows, n: p.cols)
            // The guard above checked everything encodeSharedRows checks.
            guard encoded else {
                throw SharedExpertError.dimensionMismatch("rows GEMV refused a checked shape")
            }
        }
        try project(gate, x, xStrideElements, scratchGate, intermediate)
        try project(up, x, xStrideElements, scratchUp, intermediate)
        guard let encoder = cb.timedComputeEncoder() else {
            throw SharedExpertError.dimensionMismatch("encoder alloc failed")
        }
        encoder.setComputePipelineState(geluMulPSO)
        encoder.setBuffer(scratchGate, offset: 0, index: 0)
        encoder.setBuffer(scratchUp, offset: 0, index: 1)
        encoder.setBuffer(scratchAct, offset: 0, index: 2)
        var count = UInt32(rows * intermediate)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
        let width = min(geluMulPSO.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(
            MTLSize(width: rows * intermediate, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.releaseEncoder()
        try project(down, scratchAct, intermediate, y, yStrideElements)
        return true
    }
}

public final class SharedExpertRuntime {
    private enum Implementation {
        case int4(SharedExpertInt4)
        case affine(SharedExpertAffineQuant)
        case int8(SharedExpertInt8)
    }

    private let implementation: Implementation
    public let weightBits: Int

    public init(
        context: MetalContext, weightBits: Int,
        siluActivation: Bool = false
    ) throws {
        self.weightBits = weightBits
        switch weightBits {
        case 4:
            self.implementation = .int4(
                try SharedExpertInt4(
                    context: context, siluActivation: siluActivation))
        case 6:
            self.implementation = .affine(
                try SharedExpertAffineQuant(
                    context: context, weightBits: weightBits,
                    siluActivation: siluActivation))
        case 8:
            self.implementation = .int8(
                try SharedExpertInt8(
                    context: context, siluActivation: siluActivation))
        default: throw SharedExpertError.unsupportedWeightBits(weightBits)
        }
    }

    /// `SharedExpertInt4.encodeRows` for a 4-bit shared expert; false,
    /// encoding nothing, for every other width or shape.
    public func encodeRows(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xStrideElements: Int,
        gate: SharedExpertProjection,
        up: SharedExpertProjection,
        down: SharedExpertProjection,
        y: MTLBuffer, yStrideElements: Int,
        scratchGate: MTLBuffer, scratchUp: MTLBuffer, scratchAct: MTLBuffer,
        rows: Int
    ) throws -> Bool {
        guard case .int4(let runtime) = implementation else { return false }
        return try runtime.encodeRows(
            commandBuffer: commandBuffer, x: x, xStrideElements: xStrideElements,
            gate: gate, up: up, down: down, y: y, yStrideElements: yStrideElements,
            scratchGate: scratchGate, scratchUp: scratchUp, scratchAct: scratchAct,
            rows: rows)
    }

    public func encode(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        gate: SharedExpertProjection,
        up: SharedExpertProjection,
        down: SharedExpertProjection,
        y: MTLBuffer, yOffset: Int = 0,
        scratchGate: MTLBuffer, scratchGateOffset: Int = 0,
        scratchUp: MTLBuffer, scratchUpOffset: Int = 0,
        scratchAct: MTLBuffer, scratchActOffset: Int = 0
    ) throws {
        switch implementation {
        case .int4(let runtime):
            try runtime.encode(
                commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                gate: gate, up: up, down: down, y: y, yOffset: yOffset,
                scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                scratchAct: scratchAct, scratchActOffset: scratchActOffset)
        case .int8(let runtime):
            try runtime.encode(
                commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                gate: gate, up: up, down: down, y: y, yOffset: yOffset,
                scratchAct: scratchAct, scratchActOffset: scratchActOffset)
        case .affine(let runtime):
            try runtime.encode(
                commandBuffer: commandBuffer, x: x, xOffset: xOffset,
                gate: gate, up: up, down: down, y: y, yOffset: yOffset,
                scratchGate: scratchGate, scratchGateOffset: scratchGateOffset,
                scratchUp: scratchUp, scratchUpOffset: scratchUpOffset,
                scratchAct: scratchAct, scratchActOffset: scratchActOffset)
        }
    }
}
