import Foundation
import Testing

@testable import Emone

/// Row gather over the n-gram table, against a synthetic file whose contents
/// encode their own row index so a misaddressed read is detectable rather than
/// merely wrong-looking.
@Suite("N-gram table reader")
struct NgramTableReaderTests {
    private static let rowDim = 8
    private static let rowCount: UInt64 = 64

    /// Row r is filled with the value r, so reading row r must yield r in
    /// every lane. An off-by-one or a wrong stride lands on a different row and
    /// fails loudly instead of returning plausible embedding data.
    private static func makeTable() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ngram-\(UUID().uuidString).bin")
        var bytes = [Float16]()
        bytes.reserveCapacity(Int(rowCount) * rowDim)
        for r in 0..<Int(rowCount) {
            bytes += [Float16](repeating: Float16(r), count: rowDim)
        }
        try bytes.withUnsafeBufferPointer {
            try Data(buffer: $0).write(to: url)
        }
        return url
    }

    private static func reader(_ url: URL) throws -> NgramTableReader {
        // Page cache left on for the test: the synthetic file is tiny and
        // F_NOCACHE on a just-written temp file measures nothing useful.
        try NgramTableReader(
            path: url.path, rowDim: rowDim,
            rowCount: rowCount, bypassCache: false)
    }

    @Test("Gathers the requested rows in the requested order")
    func gathersInOrder() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        let want: [UInt32] = [7, 0, 63, 31, 7]
        var out = [Float16](repeating: 0, count: want.count * Self.rowDim)
        try out.withUnsafeMutableBytes { buffer in
            try r.gather(rows: want, into: try #require(buffer.baseAddress))
        }
        for (i, row) in want.enumerated() {
            for lane in 0..<Self.rowDim {
                #expect(
                    out[i * Self.rowDim + lane] == Float16(row),
                    "slot \(i) lane \(lane) should hold row \(row)")
            }
        }
    }

    /// The concurrent gather exists only to overlap the reads; where every row
    /// lands must not change. Many rows, repeats and a descending run, against
    /// the serial gather byte for byte.
    @Test("The concurrent gather lands every row where the serial one does")
    func concurrentGatherMatchesSerial() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        var want: [UInt32] = (0..<500).map { UInt32(($0 * 37) % Int(Self.rowCount)) }
        want += [5, 5, 5] + (0..<Self.rowCount).reversed().map { UInt32($0) }
        var serial = [Float16](repeating: -1, count: want.count * Self.rowDim)
        try serial.withUnsafeMutableBytes {
            try r.gather(rows: want, into: try #require($0.baseAddress))
        }
        // Repeated rows are read once and copied, by any number of readers.
        for threads in [1, 3, 128] {
            var concurrent = [Float16](repeating: -2, count: want.count * Self.rowDim)
            try concurrent.withUnsafeMutableBytes {
                try r.gatherConcurrently(
                    rows: want, into: try #require($0.baseAddress), threads: threads)
            }
            #expect(serial == concurrent, "threads \(threads)")
            #expect(concurrent[3 * Self.rowDim] == Float16(want[3]))
        }
    }

    /// The background gather only moves the wait: after `wait()` the buffer
    /// holds exactly what the synchronous gather writes, and a refused row
    /// surfaces at `wait()`, every time it is called.
    @Test("The background gather lands what the synchronous one does")
    func backgroundGatherMatchesSynchronous() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        let want: [UInt32] = (0..<16).map { UInt32(($0 * 11) % Int(Self.rowCount)) } + [3, 3]
        var sync = [Float16](repeating: -1, count: want.count * Self.rowDim)
        try sync.withUnsafeMutableBytes {
            try r.gatherConcurrently(rows: want, into: try #require($0.baseAddress))
        }
        var background = [Float16](repeating: -2, count: want.count * Self.rowDim)
        try background.withUnsafeMutableBytes {
            let pending = r.beginGather(rows: want, into: try #require($0.baseAddress))
            try pending.wait()
            try pending.wait()
        }
        #expect(sync == background)

        let bad: [UInt32] = [1, UInt32(Self.rowCount)]
        var out = [Float16](repeating: -7, count: bad.count * Self.rowDim)
        try out.withUnsafeMutableBytes {
            let pending = r.beginGather(rows: bad, into: try #require($0.baseAddress))
            #expect(throws: NgramTableReader.Failure.self) { try pending.wait() }
            #expect(throws: NgramTableReader.Failure.self) { try pending.wait() }
        }
    }

    @Test("The concurrent gather refuses a bad row before reading any")
    func concurrentGatherChecksEveryRowFirst() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        let rows: [UInt32] = [1, 2, UInt32(Self.rowCount), 3]
        var out = [Float16](repeating: -7, count: rows.count * Self.rowDim)
        #expect(throws: NgramTableReader.Failure.self) {
            try out.withUnsafeMutableBytes { buffer in
                try r.gatherConcurrently(rows: rows, into: try #require(buffer.baseAddress))
            }
        }
        #expect(out.allSatisfy { $0 == -7 }, "nothing is written when a row is refused")
    }

    @Test("A row past the end is refused, not read out of bounds")
    func rejectsOutOfRange() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        var out = [Float16](repeating: 0, count: Self.rowDim)
        #expect(throws: NgramTableReader.Failure.self) {
            try out.withUnsafeMutableBytes { buffer in
                try r.gather(
                    rows: [UInt32(Self.rowCount)],
                    into: try #require(buffer.baseAddress))
            }
        }
    }

    @Test("A table whose size disagrees with the geometry is refused at open")
    func rejectsSizeMismatch() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        // Claiming more rows than the file holds would otherwise read
        // plausible values from wrong offsets rather than failing.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(
                path: url.path, rowDim: Self.rowDim,
                rowCount: Self.rowCount + 1,
                bypassCache: false)
        }
        // A wrong row width is the same class of error.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(
                path: url.path, rowDim: Self.rowDim * 2,
                rowCount: Self.rowCount,
                bypassCache: false)
        }
    }

    @Test("A missing table fails at open rather than at first gather")
    func rejectsMissingFile() {
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(
                path: "/nonexistent/ngram_table.bin",
                rowDim: 160, rowCount: 1, bypassCache: false)
        }
    }

    @Test("Production geometry moves ~5 KiB per token")
    func productionGatherBudget() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try Self.reader(url)
        // 160 fp16 x 16 heads at the real geometry; the fixture's rowDim is
        // smaller, so compute against the real numbers directly.
        let realRowBytes = 160 * MemoryLayout<Float16>.stride
        #expect(realRowBytes == 320)
        #expect(16 * realRowBytes == 5120)
        // And the reader reports its own geometry consistently.
        #expect(r.gatherBytes(headCount: 16) == 16 * r.rowBytes)
    }
}

extension NgramTableReaderTests {
    /// Geometry comes from `ple_constants.json`, a file on disk, not a fact of
    /// the build — so an unusable one is reported, not trapped on.
    @Test("Unusable geometry is refused, not trapped on")
    func refusesUnusableGeometry() throws {
        let url = try Self.makeTable()
        defer { try? FileManager.default.removeItem(at: url) }

        for (rowDim, rowCount) in [(0, UInt64(64)), (8, UInt64(0))] {
            #expect(throws: NgramTableReader.Failure.self) {
                _ = try NgramTableReader(
                    path: url.path, rowDim: rowDim,
                    rowCount: rowCount, bypassCache: false)
            }
        }
        // The multiplication that sizes the table must not wrap: with a row
        // count near `UInt64.max` a wrapping product collapses `expected` to a
        // small number and the size guard below would accept a table built for
        // a different geometry.
        #expect(throws: NgramTableReader.Failure.self) {
            _ = try NgramTableReader(
                path: url.path, rowDim: Int.max,
                rowCount: UInt64.max, bypassCache: false)
        }
    }
}
