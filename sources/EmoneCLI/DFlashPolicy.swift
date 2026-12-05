import Foundation

/// How many rows a DFlash verify pass checks, and what the passes would cost,
/// for `EmoneCLI dflash-accept`. Pure: no model, no GPU.
///
/// - `block(k)`: the drafter runs a block of `k` (the reference's
///   `block_size`) and every one of its `k - 1` drafts is verified.
/// - `trunc(k)`: the drafter runs its own block, and only the first `k - 1`
///   drafts are verified (a verify pass of `k` rows).
/// - `evict`: the drafter runs its own block, and each pass verifies the
///   prefix that maximizes expected tokens per millisecond, from the
///   drafter's own probabilities and a measured verify-cost table (EVICT,
///   arXiv 2605.00342, with the drafter's softmax standing in for its
///   acceptance model). Choosing one row means a plain decode step.
enum DFlashPolicy: Equatable, CustomStringConvertible {
    case block(Int)
    case trunc(Int)
    case evict

    var description: String {
        switch self {
        case .block(let k): "block:\(k)"
        case .trunc(let k): "trunc:\(k)"
        case .evict: "evict"
        }
    }

    /// Whether the drafter runs its own block size under this policy.
    var draftsFullBlock: Bool {
        if case .block = self { return false }
        return true
    }

    /// `block:8,trunc:6,evict`; nil on anything malformed.
    static func parseList(_ text: String) -> [DFlashPolicy]? {
        var policies: [DFlashPolicy] = []
        for item in text.split(separator: ",") {
            let parts = item.split(separator: ":").map(String.init)
            if parts == ["evict"] {
                policies.append(.evict)
                continue
            }
            guard parts.count == 2, parts[0] == "block" || parts[0] == "trunc",
                let k = Int(parts[1]), (2...64).contains(k)
            else { return nil }
            policies.append(parts[0] == "block" ? .block(k) : .trunc(k))
        }
        return policies.isEmpty ? nil : policies
    }
}

/// Verify-pass cost in milliseconds by row count, linear between measured
/// points and extended along the last segment past either end.
struct VerifyCostTable: Equatable {
    let points: [(rows: Int, ms: Double)]

    static func == (a: Self, b: Self) -> Bool {
        a.points.elementsEqual(b.points) { $0.rows == $1.rows && $0.ms == $1.ms }
    }

    /// `1:15,4:30,16:98`; nil on anything malformed or fewer than two points.
    init?(_ text: String) {
        var points: [(rows: Int, ms: Double)] = []
        for item in text.split(separator: ",") {
            let parts = item.split(separator: ":")
            guard parts.count == 2, let rows = Int(parts[0]), let ms = Double(parts[1]),
                rows >= 1, ms > 0
            else { return nil }
            points.append((rows, ms))
        }
        points.sort { $0.rows < $1.rows }
        let distinct = Set(points.map { $0.rows }).count == points.count
        guard points.count >= 2, distinct else { return nil }
        self.points = points
    }

    func ms(rows: Int) -> Double {
        let r = Double(rows)
        var lower = points[0]
        var upper = points[1]
        for index in 1..<points.count {
            lower = points[index - 1]
            upper = points[index]
            if rows <= upper.rows { break }
        }
        let slope = (upper.ms - lower.ms) / Double(upper.rows - lower.rows)
        return max(0.0, lower.ms + slope * (r - Double(lower.rows)))
    }
}

extension DFlashPolicy {
    /// Expected tokens a pass of `rows` rows commits when draft `i` (from 0)
    /// matches with probability `probs[i]` given every earlier one did:
    /// `1 + sum over j < rows - 1 of prod(probs[0...j])`.
    static func expectedProduced(probs: [Float], rows: Int) -> Double {
        var expected = 1.0
        var reach = 1.0
        for i in 0..<min(rows - 1, probs.count) {
            reach *= Double(probs[i])
            expected += reach
        }
        return expected
    }

    /// The row count in `1...maxRows` with the most expected tokens per
    /// millisecond. One row is a plain decode step at `decodeMs`.
    static func evictRows(
        probs: [Float], maxRows: Int, cost: VerifyCostTable, decodeMs: Double
    ) -> Int {
        evictRows(probs: probs, maxRows: maxRows) { $0 == 1 ? decodeMs : cost.ms(rows: $0) }
    }

    /// The row count in `1...maxRows` with the most expected tokens per
    /// millisecond, a pass of `rows` rows costing `passMs(rows)` (one row
    /// being a plain decode step).
    static func evictRows(
        probs: [Float], maxRows: Int, passMs: (Int) -> Double
    ) -> Int {
        var best = 1
        var bestRate = 1.0 / passMs(1)
        for rows in 2...max(2, maxRows) {
            let rate = expectedProduced(probs: probs, rows: rows) / passMs(rows)
            if rate > bestRate {
                bestRate = rate
                best = rows
            }
        }
        return best
    }
}

/// Drafter probability against observed acceptance, for each draft that was
/// actually checked (every earlier draft in its pass matched), in ten bins.
struct DraftCalibration {
    private(set) var counts = [Int](repeating: 0, count: 10)
    private(set) var hits = [Int](repeating: 0, count: 10)
    private(set) var probSums = [Double](repeating: 0, count: 10)

    mutating func record(prob: Float, matched: Bool) {
        let bin = min(9, max(0, Int(prob * 10)))
        counts[bin] += 1
        probSums[bin] += Double(prob)
        if matched { hits[bin] += 1 }
    }

    mutating func merge(_ other: DraftCalibration) {
        for i in 0..<10 {
            counts[i] += other.counts[i]
            hits[i] += other.hits[i]
            probSums[i] += other.probSums[i]
        }
    }

    /// `bin\tcount\tmean_prob\taccept_rate` lines for bins with data.
    var lines: [String] {
        (0..<10).compactMap { i in
            guard counts[i] > 0 else { return nil }
            let n = Double(counts[i])
            return String(
                format: "CALIB\t%.1f-%.1f\t%d\t%.3f\t%.3f", Double(i) / 10, Double(i + 1) / 10,
                counts[i], probSums[i] / n, Double(hits[i]) / n)
        }
    }
}
