import Foundation
import Metal

/// The exact log-probability of each of several candidate continuations
/// after one shared context: `log P(candidate | context)`, by the chain rule
/// over the candidate's own tokens.
///
/// Built for fill-in-the-blank measurement (which pronoun does the model
/// expect here?), where the answers that matter can sit far outside any
/// top-k list: every number is read from the full logits row, never bounded.
public struct CandidateScore: Sendable, Equatable {
    public let tokens: [Int32]
    /// Natural-log probability of each token given the context and the
    /// candidate's earlier tokens.
    public let logprobs: [Double]

    public var logprob: Double { logprobs.reduce(0, +) }

    public init(tokens: [Int32], logprobs: [Double]) {
        self.tokens = tokens
        self.logprobs = logprobs
    }
}

/// Prefills `context` once and scores every candidate against it.
///
/// Each candidate's first token is read from the one row the context's
/// prefill leaves, so a list of single-token candidates costs one prefill.
/// A longer candidate is teacher-forced through decode from the post-context
/// state, so candidates never see one another: a `RealForwardRunner` returns
/// to it by restoring a snapshot, any other producer by re-running the
/// context (`branchFromSnapshot: false` forces that on a runner too, which is
/// how the two are checked against each other). The numbers are the model's own distribution (`TokenLogprob`):
/// the head's logits after any softcap, nothing from the sampler.
///
/// The runner's sequence is overwritten; the caller resets or restores it.
public func scoreCandidates(
    producer: any LogitProducer,
    context: [Int32],
    candidates: [[Int32]],
    prefillConfig: PrefillRuntimeConfig,
    scratch: RawCompletionScratch,
    logitSoftcap: Float,
    branchFromSnapshot: Bool = true
) async throws -> [CandidateScore] {
    let vocab = scratch.headVocab
    guard !context.isEmpty, !candidates.isEmpty,
        candidates.allSatisfy({ !$0.isEmpty })
    else {
        throw ContinuationScoreError.emptyText(
            context: context.count, continuation: candidates.map(\.count).min() ?? 0)
    }
    for token in candidates.joined() where token < 0 || Int(token) >= vocab {
        throw ContinuationScoreError.tokenOutOfVocabulary(token)
    }
    await producer.resetSequence(slot: 0)
    let position = try await prefillForScoring(
        producer: producer, context: context, prefillConfig: prefillConfig, scratch: scratch)

    var reader = LogprobReader()
    func readRow() {
        reader.load(
            row: scratch.logits.contents().bindMemory(to: Float16.self, capacity: vocab),
            count: vocab, softcap: logitSoftcap, topCount: 0)
    }
    readRow()
    var scores = candidates.map { [Double(reader.logprob(of: $0[0]))] }

    guard candidates.contains(where: { $0.count > 1 }) else {
        return zip(candidates, scores).map { CandidateScore(tokens: $0, logprobs: $1) }
    }
    let runner = branchFromSnapshot ? producer as? RealForwardRunner : nil
    let branch = try runner?.captureInferenceState()
    for (index, candidate) in candidates.enumerated() where candidate.count > 1 {
        if let runner, let branch {
            try runner.restoreInferenceState(branch)
            try runner.prepareForContinuation(expectedPosition: position)
        } else {
            await producer.resetSequence(slot: 0)
            _ = try await prefillForScoring(
                producer: producer, context: context, prefillConfig: prefillConfig,
                scratch: scratch)
        }
        for step in 1..<candidate.count {
            try await producer.produce(
                token: candidate[step - 1], position: position + step - 1,
                into: scratch.logits)
            readRow()
            scores[index].append(Double(reader.logprob(of: candidate[step])))
        }
    }
    return zip(candidates, scores).map { CandidateScore(tokens: $0, logprobs: $1) }
}

/// Runs `context` the way a completion's prefill does and leaves its last
/// row in `scratch.logits`. Returns the next position.
func prefillForScoring(
    producer: any LogitProducer,
    context: [Int32],
    prefillConfig: PrefillRuntimeConfig,
    scratch: RawCompletionScratch,
    sequential: Bool = ProcessInfo.processInfo.environment["EMONE_PREFILL_SEQUENTIAL"] == "1"
) async throws -> Int {
    if !sequential, prefillConfig.mode == .chunked,
        let chunked = producer as? any ChunkedPrefillRunner
    {
        let result = try await chunked.prefillChunked(
            tokens: context[...], startPosition: 0, outputMode: .logits,
            config: prefillConfig, into: scratch.logits
        ) { _ in }
        guard result.seed == .logitsWritten else {
            throw PrefillError.unsupportedPrefillSeed(
                "scoring needs prefill logits but the producer returned \(result.seed)")
        }
        return result.newPosition
    }
    var position = 0
    for token in context {
        try await producer.produce(token: token, position: position, into: scratch.logits)
        position += 1
    }
    return position
}
