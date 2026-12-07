import Testing

@testable import Emone

/// The packed layout of the skinny product's weights: every value lands once,
/// where `packedIndex` says, and a lane's eight values are the row-major
/// product's eight. Loads no model and runs no GPU.
@Suite struct DFlashSkinnyLayoutTests {
    @Test func fragmentLanesCoverTheFragmentOnce() {
        var seen = Set<Int>()
        for lane in 0..<32 {
            let row = DFlashSkinnyLayout.fragmentRow(lane: lane)
            let column = DFlashSkinnyLayout.fragmentColumn(lane: lane)
            #expect((0..<8).contains(row) && [0, 2, 4, 6].contains(column))
            seen.insert(row * 8 + column)
        }
        #expect(seen.count == 32)
        // Metal's 8 x 8 fragment: lanes 0 and 1 share row 0, lane 2 starts row 1.
        #expect(DFlashSkinnyLayout.fragmentRow(lane: 1) == 0)
        #expect(DFlashSkinnyLayout.fragmentColumn(lane: 1) == 2)
        #expect(DFlashSkinnyLayout.fragmentRow(lane: 2) == 1)
        #expect(DFlashSkinnyLayout.fragmentColumn(lane: 8) == 4)
        #expect(DFlashSkinnyLayout.fragmentRow(lane: 16) == 4)
    }

    @Test(arguments: [(8, 32), (16, 64), (32, 96)])
    func packsEveryValueWhereItsLaneLoadsIt(n: Int, k: Int) {
        let source = (0..<(n * k)).map { UInt16($0) }
        var packed = [UInt16](repeating: .max, count: n * k)
        source.withUnsafeBufferPointer { bits in
            packed.withUnsafeMutableBufferPointer { out in
                guard let from = bits.baseAddress, let to = out.baseAddress else { return }
                DFlashSkinnyLayout.pack(from, n: n, k: k, into: to)
            }
        }
        #expect(Set(packed).count == n * k)
        for row in 0..<n {
            for column in 0..<k {
                let index = DFlashSkinnyLayout.packedIndex(row: row, column: column, k: k)
                #expect(packed[index] == UInt16(row * k + column))
            }
        }
        // A lane's load: fragment f of slice (row / 8), step s, is eight
        // consecutive values of one row, as the row-major kernel reads them.
        let steps = k / 32
        for slice in 0..<(n / 8) {
            for step in 0..<steps {
                for lane in 0..<32 {
                    let start = ((slice * steps + step) * 32 + lane) * 8
                    let row = slice * 8 + DFlashSkinnyLayout.fragmentRow(lane: lane)
                    let column = step * 32 + 4 * DFlashSkinnyLayout.fragmentColumn(lane: lane)
                    let expected = (0..<8).map { UInt16(row * k + column + $0) }
                    #expect(Array(packed[start..<(start + 8)]) == expected)
                }
            }
        }
    }

    @Test func refusesPartialSlicesAndSteps() {
        #expect(DFlashSkinnyLayout.accepts(n: 8, k: 32))
        #expect(!DFlashSkinnyLayout.accepts(n: 12, k: 32))
        #expect(!DFlashSkinnyLayout.accepts(n: 8, k: 48))
        #expect(!DFlashSkinnyLayout.accepts(n: 0, k: 32))
    }
}
