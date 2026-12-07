import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

/// `scoreCandidates` on a scripted producer: the logits after each token are
/// fixed per token, so every expected number is a softmax worked by hand.
@Suite("Candidate scoring")
struct CandidateScoreTests {
    private static let vocab = 8

    /// After token t the row puts `t + 1` at 3, `t + 2` at 1, the rest at 0.
    private static func row(after token: Int32) -> [Float] {
        var values = [Float](repeating: 0, count: vocab)
        values[Int(token + 1) % vocab] = 3
        values[Int(token + 2) % vocab] = 1
        return values
    }

    private static func logprob(_ target: Int32, after token: Int32) -> Double {
        let values = row(after: token).map(Double.init)
        let lse = log(values.map { exp($0) }.reduce(0, +))
        return values[Int(target)] - lse
    }

    private static func score(_ candidates: [[Int32]], context: [Int32]) async throws
        -> [CandidateScore]
    {
        let ctx = try MetalContext()
        let producer = ScriptedLogitProducer(vocabSize: vocab) { token, _ in
            .vector(row(after: token))
        }
        let scratch = try RawCompletionScratch(context: ctx, vocab: vocab)
        return try await scoreCandidates(
            producer: producer, context: context, candidates: candidates,
            prefillConfig: .off, scratch: scratch, logitSoftcap: 0)
    }

    @Test("Single-token candidates are read from the context's own row")
    func singleTokens() async throws {
        let scores = try await Self.score([[3], [4], [6]], context: [1, 2])
        for (score, target) in zip(scores, [Int32(3), 4, 6]) {
            #expect(score.tokens == [target])
            #expect(abs(score.logprob - Self.logprob(target, after: 2)) < 1e-4)
        }
        // The full-vocabulary values, not a top-k bound: the least likely
        // candidate is scored as exactly as the most likely.
        #expect(scores[0].logprob > scores[1].logprob)
        #expect(scores[1].logprob > scores[2].logprob)
    }

    @Test("A multi-token candidate is the chain rule over its own tokens")
    func chainRule() async throws {
        let scores = try await Self.score([[3, 4, 5], [5, 0]], context: [2])
        let first =
            Self.logprob(3, after: 2) + Self.logprob(4, after: 3) + Self.logprob(5, after: 4)
        #expect(abs(scores[0].logprob - first) < 1e-4)
        #expect(scores[0].logprobs.count == 3)
        // The second candidate starts from the context again, not from the
        // first candidate's last token.
        let second = Self.logprob(5, after: 2) + Self.logprob(0, after: 5)
        #expect(abs(scores[1].logprob - second) < 1e-4)
    }

    @Test("An empty context or candidate, or an id outside the vocabulary, is refused")
    func refusals() async throws {
        await #expect(throws: ContinuationScoreError.self) {
            _ = try await Self.score([[1]], context: [])
        }
        await #expect(throws: ContinuationScoreError.self) {
            _ = try await Self.score([[1], []], context: [1])
        }
        await #expect(throws: ContinuationScoreError.self) {
            _ = try await Self.score([[Int32(Self.vocab)]], context: [1])
        }
    }
}
