import Foundation

/// Verify-pass cost in milliseconds by row count, linear between measured
/// points and extended along the last segment past either end.
public struct VerifyCostTable: Equatable, Sendable {
    public let points: [(rows: Int, ms: Double)]

    public static func == (a: Self, b: Self) -> Bool {
        a.points.elementsEqual(b.points) { $0.rows == $1.rows && $0.ms == $1.ms }
    }

    /// `1:15,4:30,16:98`; nil on anything malformed or fewer than two points.
    public init?(_ text: String) {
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

    /// Verify milliseconds by rows measured on an M1 Max (Qwen 3.6 35B-A3B
    /// 4-bit, 1K context, before the faster verify kernels): where learnt
    /// costs start, before they scale to the machine they run on.
    public static let measuredPrior: VerifyCostTable = {
        guard let table = VerifyCostTable("1:17.2,2:25.4,4:36.3,6:49.7,8:60.8,12:85.5,16:109.2")
        else { preconditionFailure("the measured prior does not parse") }
        return table
    }()

    public func ms(rows: Int) -> Double {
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

/// EVICT (arXiv 2605.00342): each pass verifies the prefix of the draft with
/// the most expected tokens per millisecond, the drafter's own probabilities
/// standing in for its acceptance model. Choosing one row means a plain
/// decode step.
public enum DFlashEvict {
    /// Expected tokens a pass of `rows` rows commits when draft `i` (from 0)
    /// matches with probability `probs[i]` given every earlier one did:
    /// `1 + sum over j < rows - 1 of prod(probs[0...j])`.
    public static func expectedProduced(probs: [Float], rows: Int) -> Double {
        var expected = 1.0
        var reach = 1.0
        for i in 0..<min(rows - 1, probs.count) {
            reach *= Double(probs[i])
            expected += reach
        }
        return expected
    }

    /// The row count in `1...maxRows` with the most expected tokens per
    /// millisecond, a pass of `rows` rows costing `passMs(rows)` (one row
    /// being a plain decode step).
    public static func rows(probs: [Float], maxRows: Int, passMs: (Int) -> Double) -> Int {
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

/// EVICT's costs learnt while running. A pass of R rows costs the drafter's
/// mean pass time plus R rows' verify and commit time; a one-row pass, the
/// drafter plus a decode step. Each R's time is the median of its last
/// `window` passes shrunk toward the prior (the table, scaled by the median of
/// recent passes' measured-to-table ratios, so rows never tried move with the
/// rest; one row: `decodeMs`), the prior counting as `priorWeight` passes.
/// The drafter's time counts because every pass pays it: a pass that keeps
/// fewer tokens means more passes. Medians over a sliding window, and a pass
/// counted at no more than `stallFactor` times its current estimate, keep a
/// stall or a slow stretch (a pipeline compiled mid-run, another process
/// busy) from skewing the table for the rest of the run, while a lasting
/// change (longer context, a quieter machine) still moves it.
public struct DFlashOnlineCost: Sendable {
    public static let priorWeight = 4.0
    public static let stallFactor = 2.0
    /// How many recent passes of each row count a median is taken over.
    public static let window = 31
    /// Recent measured-to-table ratios the scale is the median of.
    public static let ratioWindow = 63
    public let table: VerifyCostTable
    public var decodeMs: Double
    private var samples: [Int: [Double]] = [:]
    private var ratios: [Double] = []
    private var draftSum = 0.0
    private var draftCount = 0

    public init(table: VerifyCostTable, decodeMs: Double) {
        self.table = table
        self.decodeMs = decodeMs
    }

    public mutating func recordDraft(ms: Double) {
        draftSum += ms
        draftCount += 1
    }

    /// One pass of `rows` rows took `ms` after the draft (a decode step for
    /// one row).
    public mutating func record(rows: Int, ms: Double) {
        let estimate = stepMs(rows: rows)
        let counted = estimate > 0 ? min(ms, Self.stallFactor * estimate) : ms
        var recent = samples[rows] ?? []
        recent.append(counted)
        if recent.count > Self.window { recent.removeFirst(recent.count - Self.window) }
        samples[rows] = recent
        let prior = table.ms(rows: rows)
        if rows > 1, prior > 0 {
            ratios.append(counted / prior)
            if ratios.count > Self.ratioWindow {
                ratios.removeFirst(ratios.count - Self.ratioWindow)
            }
        }
    }

    /// The middle value (the mean of the two middle ones for an even count);
    /// nil when empty.
    public static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
    }

    public var draftMs: Double { draftCount == 0 ? 0 : draftSum / Double(draftCount) }
    /// Measured verify time over the table's: the median of the recent
    /// verify passes' ratios.
    public var scale: Double { Self.median(ratios) ?? 1 }

    /// The time after the draft of a pass of `rows` rows.
    public func stepMs(rows: Int) -> Double {
        let prior = rows == 1 ? decodeMs : table.ms(rows: rows) * scale
        guard let recent = samples[rows], let middle = Self.median(recent) else {
            return prior
        }
        let n = Double(recent.count)
        return (prior * Self.priorWeight + middle * n) / (Self.priorWeight + n)
    }

    public func passMs(rows: Int) -> Double { draftMs + stepMs(rows: rows) }

    /// `draft=… scale=… 1:… 2:… 4:… 8:… 16:…` for a log.
    public var summary: String {
        func f2(_ value: Double) -> String { String(format: "%.2f", value) }
        let rows = [1, 2, 3, 4, 6, 8, 12, 16]
        return "draft=\(f2(draftMs)) scale=\(f2(scale)) "
            + rows.map { "\($0):\(f2(stepMs(rows: $0)))" }.joined(separator: " ")
    }
}

/// Stepping aside: when recent drafted passes cost more per token than a
/// plain decode step (at long context the drafter and the verify cost more,
/// and in free-running text the drafts land less often), decode plainly for
/// `pause` steps, then draft again. A plain step is decode's own, so the
/// tokens are the same either way.
///
/// What decides, by `Rule`:
/// - `early` (the default): the last `window` passes losing at all, or as
///   few as `probe` of them already `earlyExcess` plain steps behind plain
///   decode; after a pause, the first `probe` passes losing at all.
/// - `classic` (`EMONE_DFLASH_ASIDE=classic`): only a full window, and a
///   full window again after every pause.
///
/// Each pause that drafting loses again after doubles the next one, up to
/// `maxPause`, so a stretch where drafting never pays costs a few passes
/// per pause; a full window that wins puts the pause back to `firstPause`.
public struct DFlashStepAside: Sendable {
    public enum Rule: String, Sendable, CaseIterable {
        case early
        case classic

        /// `EMONE_DFLASH_ASIDE`, else `early`.
        public static let configured =
            Self(rawValue: ProcessInfo.processInfo.environment["EMONE_DFLASH_ASIDE"] ?? "")
            ?? .early
    }

    public static let window = 8
    /// Passes that decide early, and after a pause.
    public static let probe = 3
    /// How far behind plain decode, in plain steps, `probe` or more passes
    /// may fall before a window is cut short.
    public static let earlyExcess = 2.0
    public static let firstPause = 16
    public static let maxPause = 512
    public let rule: Rule
    /// The next pause's length.
    public private(set) var pause = firstPause
    /// Plain steps still to take before drafting again.
    public private(set) var remaining = 0
    /// Drafting again after a pause, the probe not yet decided.
    public private(set) var probing = false
    private var tokens: [Int] = []
    private var millis: [Double] = []

    public init(rule: Rule = .configured) {
        self.rule = rule
    }

    /// One drafted pass: `count` tokens committed in `ms`, against a plain
    /// step's `decodeMs` (0: unknown, so never step aside).
    public mutating func record(tokens count: Int, ms: Double, decodeMs: Double) {
        tokens.append(count)
        millis.append(ms)
        if tokens.count > Self.window {
            tokens.removeFirst()
            millis.removeFirst()
        }
        guard decodeMs > 0 else { return }
        let passes = tokens.count
        // Milliseconds these passes took beyond what plain decode would have
        // taken for their tokens.
        let excess = millis.reduce(0, +) - decodeMs * Double(tokens.reduce(0, +))
        let full = passes == Self.window
        let losing: Bool
        switch rule {
        case .classic:
            guard full else { return }
            losing = excess > 0
        case .early:
            if probing {
                guard passes >= Self.probe else { return }
                losing = excess > 0
                if !losing { probing = false }
            } else if full {
                losing = excess > 0
            } else if passes >= Self.probe, excess > Self.earlyExcess * decodeMs {
                losing = true
            } else {
                return
            }
        }
        if losing {
            remaining = pause
            pause = min(pause * 2, Self.maxPause)
            tokens.removeAll()
            millis.removeAll()
            probing = rule == .early
        } else if full {
            pause = Self.firstPause
        }
    }

    /// Whether the next step is a plain one, counting it if so.
    public mutating func takeStep() -> Bool {
        guard remaining > 0 else { return false }
        remaining -= 1
        return true
    }
}
