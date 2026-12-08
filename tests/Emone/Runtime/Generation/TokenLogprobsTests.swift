import Foundation
import Testing

@testable import Emone

@Suite("Token logprobs")
struct TokenLogprobsTests {
    private static func load(
        _ values: [Float], softcap: Float = 0, top: Int
    ) -> LogprobReader {
        let row = values.map { Float16($0) }
        var reader = LogprobReader()
        row.withUnsafeBufferPointer {
            reader.load(
                row: $0.baseAddress.unsafelyUnwrapped, count: row.count, softcap: softcap,
                topCount: top)
        }
        return reader
    }

    @Test("The row's log-probabilities sum to one")
    func normalizes() {
        let values: [Float] = [0.5, -1, 3, 2, 2, -7]
        let reader = Self.load(values, top: 0)
        let total = (0..<values.count).map { exp(reader.logprob(of: Int32($0))) }.reduce(0, +)
        #expect(abs(total - 1) < 1e-4)
        let lse = log(values.map { exp($0) }.reduce(0, +))
        #expect(abs(reader.logprob(of: 2) - (3 - lse)) < 1e-4)
        #expect(reader.top.isEmpty)
        #expect(reader.logprob(of: 99) == -.infinity)
        #expect(reader.logprob(of: -1) == -.infinity)
    }

    @Test("Alternatives come most likely first, and a tie keeps the lower id first")
    func topOrder() {
        let reader = Self.load([0.5, -1, 3, 2, 2, -7], top: 4)
        #expect(reader.top.map(\.id) == [2, 3, 4, 0])
        #expect(reader.top[1].logprob == reader.top[2].logprob)
        #expect(LogprobReader.topIDs([1, 2, 3], count: 10) == [2, 1, 0])
    }

    @Test("A softcap applies cap * tanh(x / cap) before the softmax")
    func softcap() {
        let cap: Float = 5
        let values: [Float] = [8, 1, -3]
        let capped = values.map { cap * tanh($0 / cap) }
        let lse = log(capped.map { exp($0) }.reduce(0, +))
        let reader = Self.load(values, softcap: cap, top: 1)
        #expect(abs(reader.logprob(of: 0) - (capped[0] - lse)) < 1e-3)
        #expect(reader.top.map(\.id) == [0])
    }

    @Test("A token's bytes are its own, and concatenate to the text")
    func tokenBytes() async throws {
        let tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let text = "héllo, wörld"
        let ids = tok.encode(text, addBOS: false)
        let bytes = try ids.flatMap { try #require(GFDetokenizer.bytes(of: $0, tokenizer: tok)) }
        #expect(bytes == Array(text.utf8))
        #expect(GFDetokenizer.bytes(of: -1, tokenizer: tok) == nil)
        let end = try #require(GFDetokenizer.bytes(of: tok.endOfTurnID, tokenizer: tok))
        #expect(end.lossyUTF8String == "<|im_end|>")
    }
}
