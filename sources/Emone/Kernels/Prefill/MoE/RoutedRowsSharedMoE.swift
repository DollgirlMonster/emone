import Foundation
import Metal

/// The per-row routed stage of a resident short prefill with each expert's
/// weights read once per call (`EMONE_MOE_ROWS_SHARED=1`).
///
/// `MoE.encodeRoutedRows` gives every (row, expert) pair its own simdgroups,
/// so an expert that several rows of a verify block picked is loaded and
/// unpacked once per row. Here the router's picks are grouped by expert on the
/// GPU (`short_branch_group_pairs`, work items of at most `edge` pairs), and a
/// simdgroup loads one weight row of one expert and applies it to every pair
/// of its item: gate+up+activation into the same `acts` layout, then down
/// times the routing weight into a float partial per (pair, d), then a reduce
/// that adds the residual and the eight partials in rank order.
///
/// Per row the arithmetic is the decode kernels' (see the Metal comment above
/// `moe_phase1_rows_shared`), so the output is meant to be byte-identical to
/// `encodeRoutedRows`; nothing about the grid depends on the routing and
/// nothing is read back.
final class RoutedRowsSharedMoE {
    /// Pairs per work item; must match `kMoERowsSharedEdge` in prefill.metal.
    static let edge = 4
    /// Rows of one call: the grouping kernel's pair loop and the `acts`
    /// scratch the resident rows path allocates (two blocks of 64).
    static let maxRows = 128

    private let group: MTLComputePipelineState
    private let phase1: MTLComputePipelineState
    private let phase2: MTLComputePipelineState
    private let reduce: MTLComputePipelineState
    private let device: MTLDevice
    private var sortedPairs: MTLBuffer?
    private var work: MTLBuffer?
    private var partial: MTLBuffer?
    private var capacityPairs = 0
    private var capacityPartialBytes = 0

    init(context: MetalContext, siluActivation: Bool, d: Int, f: Int, topK: Int) throws {
        let constants: [MetalFunctionConstant] =
            [
                MetalFunctionConstant(index: 0, value: .uint32(UInt32(d))),
                MetalFunctionConstant(index: 1, value: .uint32(UInt32(f))),
                MetalFunctionConstant(index: 2, value: .uint32(UInt32(topK))),
                MetalFunctionConstant(index: 3, value: .bool(true)),
            ]
            + (siluActivation ? [MetalFunctionConstant(index: 4, value: .bool(true))] : [])
        self.group = try context.pipeline("short_branch_group_pairs")
        self.phase1 = try context.pipeline("moe_phase1_rows_shared", constants: constants)
        self.phase2 = try context.pipeline("moe_phase2_rows_shared", constants: constants)
        self.reduce = try context.pipeline("moe_rows_shared_reduce_k8", constants: constants)
        self.device = context.device
    }

    /// Whether the kernels take this shape: 4-bit experts, top-8, rows a
    /// whole number of 64-wide groups, 16 gate/up rows and 8 down rows per
    /// threadgroup.
    static func accepts(d: Int, f: Int, topK: Int, weightBits: Int, numExperts: Int) -> Bool {
        weightBits == 4 && topK == 8 && d % 64 == 0 && f % 64 == 0 && f % 16 == 0
            && d % 8 == 0 && numExperts > 0 && numExperts <= 1024
    }

    private func reserve(pairs: Int, d: Int, numExperts: Int) throws {
        func make(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let made = device.makeBuffer(length: max(16, bytes), options: .storageModePrivate)
            else { throw MetalError.bufferAllocationFailed(label) }
            made.label = label
            return made
        }
        if pairs > capacityPairs {
            sortedPairs = try make(pairs * 16, "routedRowsShared.pairs")
            work = try make(
                ShortBranchGroupedMoE.workCapacity(
                    pairs: pairs, numExperts: numExperts, edge: Self.edge) * 16,
                "routedRowsShared.work")
            capacityPairs = pairs
        }
        let partialBytes = pairs * d * MemoryLayout<Float>.stride
        if partialBytes > capacityPartialBytes {
            partial = try make(partialBytes, "routedRowsShared.partial")
            capacityPartialBytes = partialBytes
        }
    }

    /// Encodes the routed stage of `rows` rows into `cb`: reads `x` rows,
    /// `routeIDs` / `routeWeights` (pair = row * topK + rank), writes `acts`
    /// ([rows * topK, f]) and `y` rows = `residual` rows + the routed mixture.
    func encode(
        commandBuffer cb: MTLCommandBuffer,
        routeIDs: MTLBuffer, routeWeights: MTLBuffer,
        x: MTLBuffer, acts: MTLBuffer, residual: MTLBuffer, y: MTLBuffer,
        expertAddresses: MTLBuffer, residentBuffers: [MTLBuffer],
        offsets: MoEExpertOffsets,
        rows: Int, topK: Int, d: Int, f: Int, numExperts: Int
    ) throws {
        precondition(rows > 0 && rows <= Self.maxRows)
        let pairs = rows * topK
        try reserve(pairs: pairs, d: d, numExperts: numExperts)
        guard let sortedPairs, let work, let partial else {
            throw MetalError.bufferAllocationFailed("routedRowsShared")
        }
        let capacity = ShortBranchGroupedMoE.workCapacity(
            pairs: pairs, numExperts: numExperts, edge: Self.edge)
        var pairCount = UInt32(pairs)
        var k = UInt32(topK)
        var experts = UInt32(numExperts)
        var cap = UInt32(capacity)
        var edgeRows = UInt32(Self.edge)
        var dimension = UInt32(d)
        var intermediate = UInt32(f)
        var rowCount = UInt32(rows)
        var routedOffsets = offsets
        let u32 = MemoryLayout<UInt32>.stride

        guard let g = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        g.setComputePipelineState(group)
        g.setBuffer(routeIDs, offset: 0, index: 0)
        g.setBuffer(routeWeights, offset: 0, index: 1)
        g.setBuffer(sortedPairs, offset: 0, index: 2)
        g.setBuffer(work, offset: 0, index: 3)
        g.setBytes(&pairCount, length: u32, index: 4)
        g.setBytes(&k, length: u32, index: 5)
        g.setBytes(&experts, length: u32, index: 6)
        g.setBytes(&cap, length: u32, index: 7)
        g.setBytes(&edgeRows, length: u32, index: 8)
        g.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(1024, group.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        g.releaseEncoder()

        guard let p1 = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        p1.setComputePipelineState(phase1)
        p1.setBuffer(expertAddresses, offset: 0, index: 0)
        p1.useResources(residentBuffers, usage: .read)
        p1.setBytes(&routedOffsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        p1.setBuffer(x, offset: 0, index: 2)
        p1.setBuffer(acts, offset: 0, index: 3)
        p1.setBuffer(sortedPairs, offset: 0, index: 4)
        p1.setBuffer(work, offset: 0, index: 5)
        p1.setBytes(&dimension, length: u32, index: 6)
        p1.setBytes(&intermediate, length: u32, index: 7)
        p1.setBytes(&k, length: u32, index: 8)
        p1.dispatchThreadgroups(
            MTLSize(width: (f + 15) / 16, height: capacity, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        p1.releaseEncoder()

        guard let p2 = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        p2.setComputePipelineState(phase2)
        p2.setBuffer(expertAddresses, offset: 0, index: 0)
        p2.useResources(residentBuffers, usage: .read)
        p2.setBytes(&routedOffsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        p2.setBuffer(acts, offset: 0, index: 2)
        p2.setBuffer(routeWeights, offset: 0, index: 3)
        p2.setBuffer(partial, offset: 0, index: 4)
        p2.setBuffer(sortedPairs, offset: 0, index: 5)
        p2.setBuffer(work, offset: 0, index: 6)
        p2.setBytes(&dimension, length: u32, index: 7)
        p2.setBytes(&intermediate, length: u32, index: 8)
        p2.setBytes(&k, length: u32, index: 9)
        p2.dispatchThreadgroups(
            MTLSize(width: (d + 7) / 8, height: capacity, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        p2.releaseEncoder()

        guard let r = cb.timedComputeEncoder() else { throw MetalError.commandEncoderFailed }
        r.setComputePipelineState(reduce)
        r.setBuffer(partial, offset: 0, index: 0)
        r.setBuffer(residual, offset: 0, index: 1)
        r.setBuffer(y, offset: 0, index: 2)
        r.setBytes(&dimension, length: u32, index: 3)
        r.setBytes(&rowCount, length: u32, index: 4)
        r.dispatchThreads(
            MTLSize(width: d, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        r.releaseEncoder()
    }
}
