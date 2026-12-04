import Foundation
import Metal
import Testing

@testable import Emone

/// The sampler may only pick an id the tokenizer can decode.
///
/// The lm_head is padded to the architecture's vocabulary (248,320 for the
/// Qwen builds) while the tokenizer's is smaller (248,077). An id in that gap
/// has no token, the detokenizer refuses it, and the request fails -- so the
/// sampler's width is the narrower of the two, while the logits buffer keeps
/// the head's full width.
@Suite struct SamplingVocabularyTests {
    @Test func theNarrowerVocabularyWins() {
        #expect(
            RawCompletionScratch.samplingVocabulary(head: 248_320, tokenizer: 248_077)
                == 248_077)
        #expect(
            RawCompletionScratch.samplingVocabulary(head: 248_077, tokenizer: 248_320)
                == 248_077)
    }

    @Test func anUnknownTokenizerVocabularyLeavesTheHeadAlone() {
        #expect(RawCompletionScratch.samplingVocabulary(head: 248_320, tokenizer: 0) == 248_320)
    }

    /// A derived vocabulary is only trusted when every special token is below
    /// it; otherwise `<|im_end|>` would be unreachable and nothing would stop.
    @Test func aDerivedVocabularyBelowASpecialTokenIsNotTrusted() {
        let specials: [Int32] = [248_044, 248_046, 248_069]
        #expect(
            GFTokenizer.samplingCeiling(
                derived: 248_077, padded: 248_320, specialIDs: specials) == 248_077)
        #expect(
            GFTokenizer.samplingCeiling(
                derived: 300, padded: 248_320, specialIDs: specials) == 248_320)
        #expect(
            GFTokenizer.samplingCeiling(
                derived: nil, padded: 248_320, specialIDs: specials) == 248_320)
    }

    /// The synthetic fixture has a hole below its special tokens, so it keeps
    /// the padded width -- the guard above, on a real tokenizer.
    @Test func theFixtureTokenizerKeepsThePaddedWidth() async throws {
        let tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        #expect(tok.decodableVocabSize == tok.vocabSize)
    }

    /// End to end on the GPU: the head's buffer is 16 wide, the sampler sees 8,
    /// and the largest logit sits in the gap. Greedy must pick inside the
    /// first 8. With the old width (sampler at 16) it picks the gap id.
    @Test func greedyNeverPicksAnIdInTheGap() throws {
        let head = 16
        let decodable = 8
        let ctx = try MetalContext()
        let scratch = try RawCompletionScratch(
            context: ctx, vocab: head, samplingVocab: decodable)
        #expect(scratch.headVocab == head)
        #expect(scratch.sampler.vocab == decodable)
        let row = scratch.logits.contents().bindMemory(to: Float16.self, capacity: head)
        for i in 0..<head { row[i] = Float16(Float(i % decodable)) }
        row[12] = 60  // the gap's untrained row, loudest of all
        let cmd = try #require(ctx.queue.makeCommandBuffer())
        try scratch.sampler.sample(
            commandBuffer: cmd, logits: scratch.logits, probs: scratch.probs,
            history: [], config: GenerationConfig(temperature: 0),
            position: 0, outToken: scratch.outToken)
        cmd.commit()
        cmd.waitUntilCompleted()
        let id = scratch.outToken.contents().load(as: UInt32.self)
        #expect(id == UInt32(decodable - 1))
    }
}
