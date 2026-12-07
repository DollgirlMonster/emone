import Accelerate
import Foundation

/// One generated token's log-probability and, when asked for, the most likely
/// alternatives at its position (OpenAI `logprobs` / `top_logprobs`).
///
/// The distribution is the model's own: the head's logits after the logit
/// softcap the sampler also applies, before temperature, penalties, top-k/p or
/// a grammar mask. That is what vLLM reports by default (`raw_logprobs`), and
/// it does not move when a client changes its sampling settings.
public struct TokenLogprob: Sendable, Equatable {
    public struct Alternative: Sendable, Equatable {
        public let id: Int32
        public let logprob: Float

        public init(id: Int32, logprob: Float) {
            self.id = id
            self.logprob = logprob
        }
    }

    public let id: Int32
    public let logprob: Float
    /// Most likely first; empty unless `top_logprobs` asked for some.
    public let top: [Alternative]

    public init(id: Int32, logprob: Float, top: [Alternative]) {
        self.id = id
        self.logprob = logprob
        self.top = top
    }
}

/// Reads one logits row into log-probabilities.
///
/// `load` copies the row before the sampler runs, because the sampler edits
/// the logits buffer in place (penalties, the grammar mask); `logprob(of:)`
/// then answers for whichever token was sampled. One reader is reused for a
/// whole generation, so the row buffer is allocated once.
public struct LogprobReader {
    /// The most alternatives a request may ask for, as in OpenAI's API.
    public static let maximumTop = 20

    private var values: [Float] = []
    private var logSumExp: Float = 0
    public private(set) var top: [TokenLogprob.Alternative] = []

    public init() {}

    /// Loads `count` logits and keeps the `topCount` most likely ids.
    public mutating func load(
        row: UnsafePointer<Float16>, count: Int, softcap: Float, topCount: Int
    ) {
        precondition(count > 0, "a logits row has at least one entry")
        if values.count != count { values = [Float](repeating: 0, count: count) }
        values.withUnsafeMutableBufferPointer { out in
            for i in 0..<count { out[i] = Float(row[i]) }
        }
        if softcap > 0 {
            // cap * tanh(x / cap), as the sampler's kernel computes it.
            vDSP.divide(values, softcap, result: &values)
            vForce.tanh(values, result: &values)
            vDSP.multiply(softcap, values, result: &values)
        }
        let peak = vDSP.maximum(values)
        let shifted = vDSP.add(-peak, values)
        let sum = vDSP.sum(vForce.exp(shifted))
        logSumExp = peak + Foundation.log(sum)
        top = Self.topIDs(values, count: min(max(topCount, 0), Self.maximumTop)).map {
            TokenLogprob.Alternative(id: Int32($0), logprob: values[$0] - logSumExp)
        }
    }

    /// The loaded row's log-probability of `id`; -infinity past its end.
    public func logprob(of id: Int32) -> Float {
        let index = Int(id)
        guard index >= 0, index < values.count else { return -.infinity }
        return values[index] - logSumExp
    }

    /// The `count` largest entries' indices, largest first; ties keep the
    /// lower id first. One pass with a short sorted list: `count` is at most
    /// 20, so almost every entry is rejected by a single comparison.
    static func topIDs(_ values: [Float], count: Int) -> [Int] {
        guard count > 0 else { return [] }
        var ids: [Int] = []
        ids.reserveCapacity(count + 1)
        var floor = -Float.infinity
        for (i, value) in values.enumerated() {
            guard ids.count < count || value > floor else { continue }
            var at = ids.count
            while at > 0, values[ids[at - 1]] < value { at -= 1 }
            ids.insert(i, at: at)
            if ids.count > count { ids.removeLast() }
            if ids.count == count { floor = values[ids[count - 1]] }
        }
        return ids
    }
}
