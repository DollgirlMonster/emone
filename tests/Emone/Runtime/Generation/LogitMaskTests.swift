import Foundation
import Testing

@testable import Emone

/// `LogitMask.apply` floors every id the mask does not allow -- including a
/// logits row's tail past the mask's vocabulary, which the head's padded rows
/// are. Ids at or above `vocab` are never allowed, so they must not keep
/// their model values.
@Suite struct LogitMaskTests {
    private func mask(vocab: Int, allowing ids: [Int32]) -> LogitMask {
        var mask = LogitMask(vocab: vocab)
        for id in ids { mask.insert(id) }
        return mask
    }

    @Test func insideTheVocabularyOnlyAllowedIdsKeepTheirValues() {
        let m = mask(vocab: 8, allowing: [1, 5])
        var row = [Float](repeating: 3, count: 8)
        m.apply(toLogits: &row)
        for i in 0..<8 {
            #expect(row[i] == ([1, 5].contains(i) ? 3 : LogitMaskFloor.single))
        }
    }

    @Test func aPaddedTailIsFlooredForFloat() {
        let m = mask(vocab: 8, allowing: [1])
        var row = [Float](repeating: 3, count: 12)
        m.apply(toLogits: &row)
        for i in 8..<12 { #expect(row[i] == LogitMaskFloor.single) }
        #expect(row[1] == 3)
    }

    @Test func aPaddedTailIsFlooredForFloat16() throws {
        let m = mask(vocab: 8, allowing: [1])
        var row = [Float16](repeating: 3, count: 12)
        try row.withUnsafeMutableBufferPointer { buffer in
            m.apply(toLogits: try #require(buffer.baseAddress), count: buffer.count)
        }
        for i in 8..<12 { #expect(row[i] == LogitMaskFloor.half) }
        #expect(row[1] == 3)
    }

    @Test func insertsOutsideTheVocabularyAreIgnored() {
        let m = mask(vocab: 8, allowing: [-1, 8, 100, 2])
        #expect(m.count == 1)
        #expect(m.contains(2))
        #expect(!m.contains(8))
    }
}
