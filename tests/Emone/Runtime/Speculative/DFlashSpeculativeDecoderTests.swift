import Foundation
import Metal
import Testing

@testable import Emone

/// `DFlashSpeculativeDecoder` driven by `runRawCompletion`, as the server
/// drives it, on the synthetic qwen toy with a tiny synthetic drafter,
/// against plain greedy decode on a second toy runner: a first request, and a
/// second that resumes on the first one's KV the way the prompt cache splices
/// it, give plain decode's tokens and KV; a generation that runs past the
/// drafter's context finishes on plain steps; and the decoder declines to
/// resume where its drafter cannot follow. `EMONE_VERIFY_ROWS` is never set in
/// the test process, so every verify block is refused and each pass drafts,
/// falls back to a decode step and keeps that one row: what is under test is
/// the bookkeeping between the target, the drafter and the completion loop.
/// Loads no model.
@Suite struct DFlashSpeculativeDecoderTests {
    private struct Rig {
        let directories: [URL]
        let decoder: DFlashSpeculativeDecoder
        let plain: RealForwardRunner
        let speculativeScratch: RawCompletionScratch
        let plainScratch: RawCompletionScratch
        let tokenizer: GFTokenizer
        let context: MetalContext

        func remove() {
            for directory in directories { try? FileManager.default.removeItem(at: directory) }
        }
    }

    private static func rig(
        drafterContext: Int, plainStart: Int = 4, oracle: Bool = false
    ) async throws -> Rig {
        let toy = try QwenToySynthetic.write(weightBits: 4)
        let drafterDirectory = try DFlashDrafterGPUTests.drafterDirectory(
            layerTypes: ["sliding_attention", "full_attention"])
        let context = try MetalContext()
        func runner() throws -> RealForwardRunner {
            let model = try Model.load(
                directoryURL: toy, device: context.device, expecting: .qwenToy())
            return try RealForwardRunner(
                model: model, context: context, maxContext: 128,
                runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true))
        }
        let target = try runner()
        let vocab = target.cfg.vocabSize
        // Armed as `makeSpeculativeBlockSession` arms it (which also needs
        // EMONE_VERIFY_ROWS), with feature rows for a whole prefill chunk.
        let session = try SpeculativeBlockSession(
            runner: target, maxRows: 4, featureLayers: DFlashDrafterGPUTests.featureLayers,
            featureRowCapacity: PrefillRuntimeConfig.defaultChunked.chunkTokens,
            samplingVocab: vocab, logitSoftcap: 0)
        target.speculativeBlock = session
        let drafter = try DFlashDrafter(
            directory: drafterDirectory, runner: target, session: session,
            maxContext: drafterContext, samplingVocab: vocab)
        var settings = DFlashSpeculativeDecoder.Settings()
        settings.policy = .block(4)
        settings.maxRows = 4
        settings.plainStart = plainStart
        settings.oracle = oracle
        let decoder = DFlashSpeculativeDecoder(
            runner: target, drafter: drafter, prefill: .defaultChunked, settings: settings,
            table: nil, decodeMs: 0, learnCosts: false)
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        return Rig(
            directories: [toy, drafterDirectory], decoder: decoder, plain: try runner(),
            speculativeScratch: try RawCompletionScratch(context: context, vocab: vocab),
            plainScratch: try RawCompletionScratch(context: context, vocab: vocab),
            tokenizer: tokenizer, context: context)
    }

    /// The emitted tokens and the result of one greedy request.
    private static func complete(
        _ rig: Rig, speculative: Bool, prompt: [Int32], start: RawCompletionStart,
        maxNew: Int
    ) async throws -> (tokens: [Int32], result: RawDecodeResult) {
        var config = GenerationConfig(maxNewTokens: maxNew, temperature: 0)
        config.ignoreStopTokens = true
        var tokens: [Int32] = []
        let producer: any LogitProducer = speculative ? rig.decoder : rig.plain
        let result = try await runRawCompletion(
            producer: producer,
            tokenizer: rig.tokenizer,
            promptIds: prompt,
            config: config,
            context: rig.context,
            scratch: speculative ? rig.speculativeScratch : rig.plainScratch,
            start: start
        ) { progress in
            if case .token(_, let id, _) = progress { tokens.append(id) }
        }
        return (tokens, result)
    }

    /// The next request's prompt as the prompt cache splices it: the KV the
    /// last one left, its uncommitted boundary token, then the new turn.
    private static func continuation(
        of result: RawDecodeResult, turn: [Int32]
    ) -> (prompt: [Int32], cached: Int) {
        (
            result.kvBackedTokenIDs + result.uncommittedBoundaryTokenIDs + turn,
            result.kvBackedTokenIDs.count
        )
    }

    @Test func resumesAConversationOnPlainDecodesTokens() async throws {
        let rig = try await Self.rig(drafterContext: 96)
        defer { rig.remove() }
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        let first = try await Self.complete(
            rig, speculative: true, prompt: prompt, start: .reset, maxNew: 10)
        let firstPlain = try await Self.complete(
            rig, speculative: false, prompt: prompt, start: .reset, maxNew: 10)
        #expect(first.tokens.count == 10)
        #expect(first.tokens == firstPlain.tokens)
        #expect(first.result.kvBackedTokenIDs == firstPlain.result.kvBackedTokenIDs)
        #expect(first.result.kvPosition == firstPlain.result.kvPosition)
        #expect(rig.decoder.history == first.result.kvBackedTokenIDs)
        #expect(rig.decoder.stats.passes > 0, "no pass drafted")

        let (next, cached) = Self.continuation(of: first.result, turn: [11, 12, 13])
        #expect(rig.decoder.canResume(promptIds: next, cached: cached))
        let second = try await Self.complete(
            rig, speculative: true, prompt: next, start: .resume(cachedPromptTokens: cached),
            maxNew: 8)
        let (plainNext, plainCached) = Self.continuation(of: firstPlain.result, turn: [11, 12, 13])
        let secondPlain = try await Self.complete(
            rig, speculative: false, prompt: plainNext,
            start: .resume(cachedPromptTokens: plainCached), maxNew: 8)
        #expect(second.tokens == secondPlain.tokens)
        #expect(second.result.cachedPromptTokens == cached)
        #expect(second.result.computedPrefillTokens == next.count - cached)
        #expect(second.result.kvBackedTokenIDs == secondPlain.result.kvBackedTokenIDs)
        #expect(rig.decoder.history == second.result.kvBackedTokenIDs)
        #expect(rig.decoder.position == rig.decoder.runner.continuationPosition)
    }

    /// A reply starts with plain steps: the prompt's features and theirs
    /// wait for the first draft, which takes them all, and the tokens are
    /// plain decode's.
    @Test func startsEachReplyWithPlainSteps() async throws {
        let rig = try await Self.rig(drafterContext: 96, plainStart: 3)
        defer { rig.remove() }
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        let plain = try await Self.complete(
            rig, speculative: false, prompt: prompt, start: .reset, maxNew: 8)
        let decoder = rig.decoder
        var next = try await decoder.prepare(promptIds: prompt)
        #expect(decoder.drafter.contextCount == 0, "the prompt's features wait for a draft")
        var tokens = [next]
        for step in 1...3 {
            let out = try await decoder.advance(boundaryToken: next)
            #expect(out.tokenIDs.count == 1)
            tokens += out.tokenIDs
            next = out.tokenIDs[0]
            #expect(decoder.stats.passes == 0)
            #expect(decoder.stats.asideSteps == step)
        }
        #expect(decoder.drafter.contextCount == 0)
        while tokens.count < 8 {
            let out = try await decoder.advance(boundaryToken: next, limit: 8 - tokens.count)
            tokens += out.tokenIDs
            guard let last = out.tokenIDs.last else { break }
            next = last
        }
        #expect(decoder.stats.passes > 0)
        #expect(decoder.drafter.contextCount >= prompt.count + 3)
        #expect(tokens == plain.tokens)
        #expect(decoder.history == prompt + tokens.dropLast())
    }

    /// A trace names every step in order, each at the position after the
    /// last one's kept tokens, with the drafter's probabilities and the
    /// target's confidence; the oracle drafts at every position (each block
    /// is refused here, so each keeps its decode step) and the tokens are
    /// still plain decode's.
    @Test(arguments: [false, true])
    func tracesEveryStep(oracle: Bool) async throws {
        let rig = try await Self.rig(drafterContext: 96, plainStart: 2, oracle: oracle)
        defer { rig.remove() }
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        var steps: [DFlashSpeculativeDecoder.Trace] = []
        rig.decoder.onTrace = { steps.append($0) }
        let traced = try await Self.complete(
            rig, speculative: true, prompt: prompt, start: .reset, maxNew: 10)
        let plain = try await Self.complete(
            rig, speculative: false, prompt: prompt, start: .reset, maxNew: 10)
        #expect(traced.tokens == plain.tokens)
        #expect(!steps.isEmpty)
        #expect(steps.first?.position == prompt.count)
        for (step, after) in zip(steps, steps.dropFirst()) {
            #expect(after.position == step.position + step.accepted + 1)
        }
        let kinds = steps.map { $0.kind }
        if oracle {
            #expect(kinds.allSatisfy { $0 == .decode })
            #expect(rig.decoder.stats.passes == steps.count)
        } else {
            #expect(Array(kinds.prefix(2)) == [.aside, .aside])
            #expect(kinds.dropFirst(2).allSatisfy { $0 == .decode })
        }
        for step in steps {
            #expect(step.draftProbs.count == (step.kind == .aside ? 0 : 3))
            #expect(step.targetProbs.count == 1)
            #expect(step.targetProbs.allSatisfy { $0 > 0 && $0 <= 1 })
        }
    }

    /// The host's confidence readout: the largest softmax probability of the
    /// sampling vocabulary's logits, capped first when the model caps them.
    @Test func readsTheTargetsConfidence() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let logits: [Float16] = [1, 3, -2, 3, 0.5, -.infinity]
        let buffer = try #require(
            device.makeBuffer(
                bytes: logits, length: logits.count * MemoryLayout<Float16>.stride,
                options: .storageModeShared))
        for cap: Float in [0, 2] {
            let capped = logits.map { raw -> Float in
                cap > 0 ? cap * tanhf(Float(raw) / cap) : Float(raw)
            }
            let top = capped.max() ?? 0
            let expected = 1 / capped.map { expf($0 - top) }.reduce(0, +)
            let read = RealForwardRunner.topProbability(buffer, count: logits.count, softcap: cap)
            #expect(abs(read - expected) < 1e-6)
        }
        let firstTwo = RealForwardRunner.topProbability(buffer, count: 2, softcap: 0)
        #expect(abs(firstTwo - 1 / (1 + expf(-2))) < 1e-6)
        let none: [Float16] = [.nan, -.infinity]
        let empty = try #require(
            device.makeBuffer(
                bytes: none, length: none.count * MemoryLayout<Float16>.stride,
                options: .storageModeShared))
        #expect(RealForwardRunner.topProbability(empty, count: 2, softcap: 0) == 0)
    }

    @Test func declinesToResumeWhereTheDrafterCannotFollow() async throws {
        let rig = try await Self.rig(drafterContext: 96)
        defer { rig.remove() }
        let first = try await Self.complete(
            rig, speculative: true, prompt: [1, 2, 3, 4, 5], start: .reset, maxNew: 6)
        let (next, cached) = Self.continuation(of: first.result, turn: [11, 12])
        #expect(rig.decoder.canResume(promptIds: next, cached: cached))
        // Another conversation's prefix.
        var other = next
        other[0] = 9
        #expect(!rig.decoder.canResume(promptIds: other, cached: cached))
        // Nothing to prefill, or more than the KV holds.
        #expect(!rig.decoder.canResume(promptIds: next, cached: next.count))
        #expect(!rig.decoder.canResume(promptIds: next + [1], cached: cached + 1))
        // Cut short part way: the next request starts from a clean target.
        await rig.decoder.abandon()
        #expect(rig.decoder.history.isEmpty)
        #expect(rig.decoder.runner.continuationPosition == 0)
        #expect(!rig.decoder.canResume(promptIds: next, cached: cached))
    }

    /// A drafter context of 16 drafts after positions up to 11 (a block of 4
    /// and the token before it); the rest of the generation is plain steps.
    @Test func finishesOnPlainStepsPastTheDrafter() async throws {
        let rig = try await Self.rig(drafterContext: 16)
        defer { rig.remove() }
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7]
        #expect(rig.decoder.fits(promptTokens: prompt.count))
        #expect(!rig.decoder.fits(promptTokens: 12))
        let spec = try await Self.complete(
            rig, speculative: true, prompt: prompt, start: .reset, maxNew: 20)
        let plain = try await Self.complete(
            rig, speculative: false, prompt: prompt, start: .reset, maxNew: 20)
        #expect(spec.tokens == plain.tokens)
        #expect(spec.result.kvBackedTokenIDs == plain.result.kvBackedTokenIDs)
        #expect(rig.decoder.stats.passes > 0)
        #expect(rig.decoder.stats.asideSteps > 0, "never stepped past the drafter")
        #expect(rig.decoder.drafter.contextCount <= 16)
        // The KV runs past what the drafter holds, so it cannot resume there.
        let (next, cached) = Self.continuation(of: spec.result, turn: [11])
        #expect(!rig.decoder.canResume(promptIds: next, cached: cached))
    }
}
