import Foundation
import Metal
import Testing
import EmoneValidationSupport

@testable import Emone

extension RawCompletionLoopTests {
    /// Each generated token's logprob arrives just before its `.token`, and is
    /// the row's own log-softmax at the sampled id, read before the sampler
    /// touched the row. The stop token is not reported.
    @Test func logprobsPrecedeTheirTokensAndMatchTheRow() async throws {
        let tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let idA = try #require(tok.encode("a", addBOS: false).first)
        let idB = try #require(tok.encode("b", addBOS: false).first)
        let end = tok.eosID
        // A row where the winner has logit 2, one rival 1, every other -30:
        // log p(winner) = 2 - log(e^2 + e^1 + (V-2) e^-30).
        let vocab = tok.vocabSize
        @Sendable func row(_ winner: Int32, rival: Int32) -> ScriptedLogitProducer.Step {
            var values = [Float](repeating: -30, count: vocab)
            values[Int(rival)] = 1
            values[Int(winner)] = 2
            return .vector(values)
        }
        let script: [Int32: (Int32, Int32)] = [idA: (idB, idA), idB: (end, idB)]
        let (collected, result) = try await runLoop(
            step: { input, _ in
                let (winner, rival) = script[input] ?? (idA, idB)
                return row(winner, rival: rival)
            },
            config: {
                var config = GenerationConfig(maxNewTokens: 10, temperature: 0)
                config.logprobs = 2
                return config
            }())
        #expect(result.reason == .eos)
        #expect(collected.tokens.map(\.1) == [idA, idB])
        #expect(collected.logprobs.map(\.id) == [idA, idB])
        #expect(collected.order.filter { $0 != "p" } == ["l", "t", "l", "t"])
        let expected = 2 - log(exp(2) + exp(1) + Float(vocab - 2) * exp(-30))
        for (entry, rival) in zip(collected.logprobs, [idB, idA]) {
            #expect(abs(entry.logprob - expected) < 1e-3)
            #expect(entry.top.map(\.id) == [entry.id, rival])
            #expect(abs(entry.top[1].logprob - (expected - 1)) < 1e-3)
        }
    }

    @Test func noLogprobsUnlessAsked() async throws {
        let tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let idA = try #require(tok.encode("a", addBOS: false).first)
        let (collected, _) = try await runLoop(
            seq: [idA, idA], end: tok.eosID,
            config: GenerationConfig(maxNewTokens: 5, temperature: 0))
        #expect(collected.logprobs.isEmpty)
    }

    @Test func logprobsOutOfRangeAreRefused() {
        var config = GenerationConfig(maxNewTokens: 5, temperature: 0)
        config.logprobs = LogprobReader.maximumTop + 1
        #expect(throws: GeneratorError.self) { try config.validate() }
        config.logprobs = -1
        #expect(throws: GeneratorError.self) { try config.validate() }
        config.logprobs = 0
        #expect(throws: Never.self) { try config.validate() }
    }
}
