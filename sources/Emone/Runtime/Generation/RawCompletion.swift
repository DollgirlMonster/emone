import Foundation
import Metal

/// Streaming callbacks from `runRawCompletion`. `.prefill` reports monotonic
/// producer-defined prompt progress; scalar replay reports per token, while a
/// prefill-capable producer may report per internal chunk. `.token` fires per
/// decoded non-stop token; `.tail` carries the detokenizer flush remainder at a
/// stop boundary. `.logprob` comes immediately before its token's `.token`,
/// and only when `GenerationConfig.logprobs` asked for it.
public enum RawDecodeProgress: Sendable {
    case prefill(done: Int, total: Int)
    case token(index: Int, id: Int32, delta: String)
    case tail(String)
    case logprob(TokenLogprob)
}

public enum RawCompletionStart: Sendable, Equatable {
    case reset
    case resume(cachedPromptTokens: Int)
}

public struct RawDecodeResult: Sendable {
    public let prefillTokens: Int
    public let cachedPromptTokens: Int
    public let computedPrefillTokens: Int
    public let prefillSeconds: Double
    public let newTokens: Int
    public let decodeSeconds: Double
    public let reason: StopReason
    public let kvPosition: Int
    public let kvBackedTokenIDs: [Int32]
    public let uncommittedBoundaryTokenIDs: [Int32]

    /// This result as if the turn had ended on `boundary`: the same KV rows,
    /// the stop reason an ended turn has, and `boundary` as the one token the
    /// KV does not hold. For a reply the model did not sample (a prefilled one),
    /// where the single token the runner did sample is not part of the turn.
    public func endingTurn(boundary: Int32) -> RawDecodeResult {
        RawDecodeResult(
            prefillTokens: prefillTokens, cachedPromptTokens: cachedPromptTokens,
            computedPrefillTokens: computedPrefillTokens, prefillSeconds: prefillSeconds,
            newTokens: 0, decodeSeconds: decodeSeconds, reason: .endOfTurn,
            kvPosition: kvPosition, kvBackedTokenIDs: kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: [boundary])
    }
}

/// Preallocated per-generation buffers (two 512 KiB vocab buffers plus a token
/// slot) and sampler. A warm session reuses them for every token, avoiding
/// per-token Metal buffer allocation.
///
/// unchecked-invariant: the buffers and sampler are exclusively owned by one
/// generation at a time — the single-in-flight guard upstream is the contract.
public struct RawCompletionScratch: @unchecked Sendable {
    let logits: MTLBuffer
    let probs: MTLBuffer
    let outToken: MTLBuffer
    let sampler: Sampler
    /// Rows the head writes into `logits`: the padded lm_head width. The
    /// sampler may see fewer (`sampler.vocab`); see `samplingVocabulary`.
    let headVocab: Int

    /// The width the sampler may pick from: the narrower of the head's padded
    /// vocabulary and the ids the tokenizer can decode. An id past the
    /// tokenizer's count has no token, so the detokenizer refuses it and the
    /// request fails; sampling below it makes those ids unreachable, and costs
    /// nothing for any id a checkpoint actually produces. A tokenizer that
    /// reports no vocabulary leaves the head's width alone.
    public static func samplingVocabulary(head: Int, tokenizer: Int) -> Int {
        guard tokenizer > 0 else { return head }
        return min(head, tokenizer)
    }

    /// `vocab` sizes the buffers to the head's rows; `samplingVocab`, when
    /// given, narrows what the sampler reads (see `samplingVocabulary`).
    public init(
        context: MetalContext, vocab: Int, samplingVocab: Int? = nil,
        logitSoftcap: Float = 0.0
    ) throws {
        guard
            let logits = context.device.makeBuffer(
                length: vocab * MemoryLayout<Float16>.size,
                options: .storageModeShared),
            let probs = context.device.makeBuffer(
                length: vocab * MemoryLayout<Float16>.size,
                options: .storageModeShared),
            let outToken = context.device.makeBuffer(
                length: MemoryLayout<UInt32>.size,
                options: .storageModeShared)
        else {
            throw ModelError.residentBufferWrapFailed
        }
        self.logits = logits
        self.probs = probs
        self.outToken = outToken
        self.headVocab = vocab
        self.sampler = try Sampler(
            context: context,
            vocab: Self.samplingVocabulary(head: vocab, tokenizer: samplingVocab ?? vocab),
            logitSoftcap: logitSoftcap)
    }
}

extension GenerationConfig {
    /// A pure-greedy config can use the fused head's GPU argmax
    /// (`RealForwardRunner.lastGreedyToken`) instead of sampling from the
    /// logits buffer. Anything else needs real logits.
    public var isPureGreedy: Bool {
        temperature == 0 && presencePenalty == 0 && repetitionPenalty == 1
    }

}

/// Raw-completion prefill + decode loop shared by the CLI and the server.
/// Consumes pre-encoded `promptIds` (BOS + verbatim encode upstream — no chat
/// template). Stop handling, detokenizer flush ordering, and history append
/// ordering are shared by both front ends.
///
/// When the producer runs the fused lm_head (`RealForwardRunner` default) the
/// logits buffer is never written; the loop then requires a pure-greedy config
/// and reads `lastGreedyToken`. Callers with sampling configs must construct
/// the runner with `forceLogitsHead: true`.
/// lint:allow-long the generation loop: continuation validation, the prefill
/// mode switch, then token-by-token decode with stop matching and progress
/// reporting. The loop body reads and writes the same half-dozen pieces of
/// decode state on every iteration, so splitting it would thread that state
/// back through parameters on every call.
public func runRawCompletion(
    producer: any LogitProducer,
    tokenizer: GFTokenizer,
    // Resistance is futile. Your biological and technological
    // distinctiveness will be added to our own. Your culture will
    // adapt to service us. We are the Borg.
    promptIds: [Int32],
    config: GenerationConfig,
    context: MetalContext,
    scratch: RawCompletionScratch,
    prefillConfig: PrefillRuntimeConfig = .defaultChunked,
    start: RawCompletionStart = .reset,
    slot: Int = 0,
    captureBoundaries: [Int] = [],
    captureAnchor: Int? = nil,
    captureMaxBytes: Int? = nil,
    onCapture: ((Int, InferenceStateSnapshot) -> Void)? = nil,
    shouldStop: () -> Bool = { false },
    onProgress: (RawDecodeProgress) -> Void
) async throws -> RawDecodeResult {
    if let mtp = producer as? StreamingMTPDecoder {
        // One draft decoder drafts for one sequence; a batched slot has no MTP
        // state of its own yet (see the plan's MTP note).
        guard slot == 0 else {
            throw GeneratorError.invalidGenerationConfig(
                "the MTP decode path is single-sequence; slot \(slot) is not supported")
        }
        // A grammar is a per-token contract with the sampler, and the MTP path
        // drafts several tokens ahead of it; its own sampling never consults a
        // mask. Serving a schema through MTP would emit unconstrained tokens,
        // so the request takes the ordinary path instead.
        guard config.constraint == nil else {
            throw GeneratorError.invalidGenerationConfig(
                "constrained decoding does not support the MTP decode path")
        }
        // Accepted drafts never pass through the logits row one at a time.
        guard config.logprobs == nil else {
            throw GeneratorError.invalidGenerationConfig(
                "logprobs are not available on the MTP decode path")
        }
        return try await runBlockSpeculativeCompletion(
            decoder: mtp,
            tokenizer: tokenizer,
            promptIds: promptIds,
            config: config,
            scratch: scratch,
            prefillConfig: prefillConfig,
            start: start,
            shouldStop: shouldStop,
            onProgress: onProgress)
    }
    if let dflash = producer as? DFlashSpeculativeDecoder {
        // One drafter drafts for one sequence, greedily, and never consults a
        // grammar: the same limits as MTP above.
        guard slot == 0, config.constraint == nil, config.logprobs == nil else {
            throw GeneratorError.invalidGenerationConfig(
                "the DFlash decode path is single-sequence and unconstrained, without logprobs")
        }
        return try await runBlockSpeculativeCompletion(
            decoder: dflash,
            tokenizer: tokenizer,
            promptIds: promptIds,
            config: config,
            scratch: scratch,
            prefillConfig: prefillConfig,
            start: start,
            shouldStop: shouldStop,
            onProgress: onProgress)
    }
    try config.validate()
    guard !promptIds.isEmpty else {
        throw GeneratorError.emptyPrompt
    }
    let fusedRunner = producer as? RealForwardRunner
    let fusedGreedy = fusedRunner?.usesFusedGreedyHead == true
    guard !fusedGreedy || config.isPureGreedy else {
        throw PrefillError.unsupportedPrefillSeed(
            "the fused-head producer cannot serve this sampling configuration; use a logits head")
    }
    // The fused head picks its token without ever writing the logits buffer a
    // mask would edit, so a constrained request must take the logits path.
    guard !fusedGreedy || config.constraint == nil else {
        throw GeneratorError.invalidGenerationConfig(
            "constrained decoding needs the logits head; the fused greedy head cannot be masked")
    }
    // Logprobs read the logits row, which the fused head never writes.
    guard !fusedGreedy || config.logprobs == nil else {
        throw GeneratorError.invalidGenerationConfig(
            "logprobs need the logits head; the fused greedy head writes no logits")
    }

    let cachedPromptTokens: Int
    switch start {
    case .reset:
        cachedPromptTokens = 0
    case .resume(let count):
        guard count > 0, count < promptIds.count else {
            throw GeneratorError.invalidContinuation(
                "cached prompt token count must be greater than zero and less than the effective prompt"
            )
        }
        guard producer is any ContinuableLogitProducer else {
            throw GeneratorError.invalidContinuation(
                "producer does not support continuation")
        }
        cachedPromptTokens = count
    }
    let computedPrefillTokens = promptIds.count - cachedPromptTokens

    var detok = GFDetokenizer(tokenizer: tokenizer)
    var history = Array(promptIds.prefix(cachedPromptTokens))
    history.reserveCapacity(promptIds.count + config.maxNewTokens)

    if let context = producer as? any ContextWindowReporting {
        // A resume already occupies `cachedPromptTokens` KV rows, so only the
        // uncached prompt plus the response is new work — it must fit the
        // remaining capacity. Algebraically this is the final-KV-position
        // bound (`promptIds.count + maxNewTokens <= maxContext`); written in
        // remaining-capacity form so near-maxContext continuations are not
        // over-rejected (R9).
        let newRows = (promptIds.count - cachedPromptTokens) + config.maxNewTokens
        let remainingCapacity = context.maxContext - cachedPromptTokens
        if newRows > remainingCapacity {
            throw GeneratorError.contextOverflow(
                prompt: promptIds.count,
                maxNew: config.maxNewTokens,
                maxContext: context.maxContext)
        }
    }
    let budgetHint = producer as? any DecodeBudgetHinting
    budgetHint?.setDecodeBudget(config.maxNewTokens)
    defer { budgetHint?.setDecodeBudget(nil) }
    switch start {
    case .reset:
        await producer.resetSequence(slot: slot)
    case .resume:
        // Re-derive the conformance rather than force-cast on the guard 30
        // lines above: a trap here would take down the server process, and the
        // invariant is far enough away to be broken by an unrelated edit.
        guard let continuable = producer as? any ContinuableLogitProducer else {
            throw GeneratorError.invalidContinuation(
                "producer does not support continuation")
        }
        try continuable.prepareForContinuation(expectedPosition: cachedPromptTokens)
    }
    let prefillStart = Date()
    var position = cachedPromptTokens
    var prefillSeed: PrefillSeed?
    let prefillTokens = promptIds[cachedPromptTokens...]
    // Only slot 0 can use chunked prefill: that path writes slot 0's KV region
    // (slot-aware chunked prefill is not implemented yet). Another slot prefills
    // by running its prompt through the decode step, which is slot-aware. Slot 0
    // keeps the chunked fast path, so the single-sequence behaviour is unchanged.
    // EMONE_PREFILL_SEQUENTIAL=1 runs the prompt through the decode step a
    // token at a time: the reference a chunked prefill path is compared with.
    let prefillMode: PrefillRuntimeConfig.Mode =
        ProcessInfo.processInfo.environment["EMONE_PREFILL_SEQUENTIAL"] == "1"
        ? .off : prefillConfig.mode
    switch prefillMode {
    case .chunked:
        // A producer without the conformance cannot run chunked prefill at all,
        // which is an unsupported configuration rather than a crash.
        guard let chunked = producer as? any ChunkedPrefillRunner else {
            throw PrefillError.chunkedUnsupported(
                PrefillError.chunkedRequiresChunkedRunnerReason)
        }
        let mode: PrefillOutputMode = fusedGreedy ? .greedyIfAvailable : .logits
        // Optional mid-prefill checkpoints (the server's token-prefix frontier
        // cache). Each position in `captureBoundaries` splits the prefill into
        // one more adjacent chunked call, and the state snapshot taken between
        // the calls is handed to `onCapture`. A boundary is used only when it
        // sits a whole number of chunks past the current position, so it lands
        // on a span boundary `PrefillChunkPlanner` would have cut anyway: the
        // spans run are the same ones, in the same order, as a single call.
        // The one exception is `captureAnchor`, which the caller asks for
        // knowing it costs an extra partial chunk (see `capturePositions`).
        // Only a slot-0 `RealForwardRunner` can snapshot its state.
        if let onCapture, slot == 0, let capturing = producer as? RealForwardRunner {
            for boundary in capturePositions(
                captureBoundaries, from: position,
                promptCount: promptIds.count, chunkTokens: prefillConfig.chunkTokens,
                anchor: captureAnchor)
            {
                // The seed is discarded: the final call below rewrites it.
                _ = try await chunked.prefillChunked(
                    tokens: promptIds[position..<boundary],
                    startPosition: position,
                    slot: slot,
                    outputMode: mode,
                    config: prefillConfig,
                    into: scratch.logits
                ) { [position] done in
                    onProgress(.prefill(done: position + done, total: promptIds.count))
                }
                history.append(contentsOf: promptIds[position..<boundary])
                position = boundary
                // Best-effort: a checkpoint that cannot be captured (or is over
                // the caller's ceiling) only means a later request re-prefills
                // that span. The prefill itself already succeeded. Logged, so
                // a frontier that never stores anything says why.
                do {
                    let snapshot = try capturing.captureInferenceState(
                        maximumBytes: captureMaxBytes)
                    onCapture(boundary, snapshot)
                } catch {
                    let line = frontierCaptureSkippedLine(position: boundary, error: error)
                    FileHandle.standardError.write(Data(line.utf8))
                }
            }
        }
        let result = try await chunked.prefillChunked(
            tokens: promptIds[position...],
            startPosition: position,
            slot: slot,
            outputMode: mode,
            config: prefillConfig,
            into: scratch.logits
        ) { [position] done in
            onProgress(.prefill(done: position + done, total: promptIds.count))
        }
        if mode == .logits, result.seed != .logitsWritten {
            throw PrefillError.unsupportedPrefillSeed(
                "RawCompletion chunked prefill requested logits but producer returned \(result.seed)"
            )
        }
        if case .greedyToken = result.seed, !config.isPureGreedy {
            throw PrefillError.unsupportedPrefillSeed(
                "RawCompletion chunked prefill returned a greedy token for a sampling config")
        }
        history.append(contentsOf: promptIds[position...])
        position = result.newPosition
        prefillSeed = result.seed
    case .off:
        for t in prefillTokens {
            try Task.checkCancellation()
            try await producer.produce(
                token: t, position: position, slot: slot,
                into: scratch.logits)
            position += 1
            history.append(t)
            onProgress(.prefill(done: position, total: promptIds.count))
        }
    }

    let decodeStart = Date()
    let prefillSeconds = decodeStart.timeIntervalSince(prefillStart)
    traceDecodeStartMemory(promptTokens: promptIds.count)
    // The scratch sampler persists across generations; its incremental
    // repetition-penalty history is per-generation (R25).
    scratch.sampler.resetPenaltyHistory()
    var stopMatcher = StreamingStopMatcher(stops: config.stopStrings)
    var generated = 0
    var reason: StopReason = .maxTokens
    var uncommittedBoundaryTokenIDs: [Int32] = []
    var toolCallMarkers = ToolCallMarkerCounter()
    var loopMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    // Only a request that asked for logprobs reads the row; the rest of the
    // loop is unchanged for every other one.
    var logprobReader = config.logprobs == nil ? nil : LogprobReader()

    while true {
        try Task.checkCancellation()

        let tokenID: Int32
        let tSample = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        // Before the sampler, which edits the row in place. Every step on this
        // path has a logits row: the fused head is refused above.
        if let topCount = config.logprobs {
            logprobReader?.load(
                row: scratch.logits.contents().bindMemory(
                    to: Float16.self, capacity: scratch.sampler.vocab),
                count: scratch.sampler.vocab, softcap: scratch.sampler.logitSoftcap,
                topCount: topCount)
        }
        if generated == 0, let seed = prefillSeed {
            switch seed {
            case .greedyToken(let token):
                tokenID = Int32(bitPattern: token)
            case .logitsWritten:
                tokenID = try sampleOnce(
                    scratch: scratch, context: context,
                    history: history, config: config, position: generated,
                    timing: fusedRunner)
            }
        } else if fusedGreedy {
            guard let fusedRunner else {
                throw ModelError.internalInconsistency(
                    detail: "greedy fused decoding needs the fused runner")
            }
            tokenID = Int32(bitPattern: fusedRunner.lastGreedyToken)
        } else {
            tokenID = try sampleOnce(
                scratch: scratch, context: context,
                history: history, config: config, position: generated,
                timing: fusedRunner)
        }
        fusedRunner?.totalLoopSampleNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tSample
        generated += 1
        // The mask was built from the state before this token; move the
        // grammar over it now, so the next position's mask is the next
        // position's. A rejection here cannot be the model's fault -- the
        // sampler only ever saw allowed ids -- so it is reported, never
        // shrugged off, exactly like an out-of-range id.
        if let constraint = config.constraint, !constraint.observe(tokenID) {
            throw GeneratorError.constrainedDecodeViolation(id: tokenID)
        }
        uncommittedBoundaryTokenIDs = [tokenID]
        toolCallMarkers.observe(
            tokenID,
            start: tokenizer.toolCallStartID,
            end: tokenizer.toolCallEndID)

        if !config.ignoreStopTokens,
            tokenizer.stopTokenIDs.contains(tokenID) || config.extraStopTokens.contains(tokenID)
        {
            if tokenID == tokenizer.endOfTurnID {
                // The stop token says the turn ended, not why: `<|im_end|>`
                // closes both a prose answer and a tool call. `toolCalls` is
                // the reason the callers branch on, so it has to come from the
                // turn's own tokens.
                reason = toolCallMarkers.isCompleteToolTurn ? .toolCalls : .endOfTurn
            } else {
                reason = .eos
            }
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            break
        }

        let delta = try detok.push(tokenID)
        let visible = stopMatcher.push(delta)
        let tProgress = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if let logprobReader {
            onProgress(
                .logprob(
                    TokenLogprob(
                        id: tokenID, logprob: logprobReader.logprob(of: tokenID),
                        top: logprobReader.top)))
        }
        onProgress(.token(index: generated - 1, id: tokenID, delta: visible))
        fusedRunner?.totalLoopProgressNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tProgress

        let hitStopString = stopMatcher.isStopped || shouldStop()
        let hitMax = generated >= config.maxNewTokens
        if hitStopString || hitMax {
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            if hitStopString {
                // A configured stop string truncates output; the caller's
                // external stop signal reports `.external` instead (R35).
                reason = stopMatcher.isStopped ? .stopString : .external
            } else {
                reason = .maxTokens
            }
            break
        }

        history.append(tokenID)
        // Everything since the previous produce returned that is neither the
        // sampler nor the callback: stop matching, detokenizing, bookkeeping.
        if let fusedRunner {
            let now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            fusedRunner.totalLoopOtherNanos &+= now - loopMark
        }
        try await producer.produce(
            token: tokenID, position: position, slot: slot,
            into: scratch.logits)
        loopMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        position += 1
        uncommittedBoundaryTokenIDs.removeAll(keepingCapacity: true)
    }

    return RawDecodeResult(
        prefillTokens: promptIds.count,
        cachedPromptTokens: cachedPromptTokens,
        computedPrefillTokens: computedPrefillTokens,
        prefillSeconds: prefillSeconds,
        newTokens: generated,
        decodeSeconds: Date().timeIntervalSince(decodeStart),
        reason: reason,
        kvPosition: position,
        kvBackedTokenIDs: history,
        uncommittedBoundaryTokenIDs: uncommittedBoundaryTokenIDs)
}

/// A decoder that commits several tokens a step (MTP, DFlash): prepared on a
/// prompt, then advanced past each boundary token. Greedy only.
protocol BlockSpeculativeDecoding: AnyObject, Sendable {
    /// Prefills `promptIds` (from `cached` when the KV already holds that
    /// many of its tokens) and returns the first token. `onProgress` gets the
    /// positions prefilled so far.
    func prepareBlocks(
        promptIds: [Int32], cached: Int, config: GenerationConfig,
        prefillConfig: PrefillRuntimeConfig, logits: MTLBuffer, onProgress: (Int) -> Void
    ) async throws -> Int32
    /// Commits `boundaryToken` and returns the tokens one step yields after
    /// it (at most `limit`), the first `backedPrefixCount` already in the KV.
    func advanceBlocks(
        boundaryToken: Int32, limit: Int
    ) async throws -> (tokenIDs: [Int32], backedPrefixCount: Int)
    /// The target's KV position.
    var blockPosition: Int { get }
}

extension StreamingMTPDecoder: BlockSpeculativeDecoding {
    func prepareBlocks(
        promptIds: [Int32], cached: Int, config: GenerationConfig,
        prefillConfig: PrefillRuntimeConfig, logits: MTLBuffer, onProgress: (Int) -> Void
    ) async throws -> Int32 {
        guard cached == 0 else {
            throw GeneratorError.invalidContinuation(
                "MTP continuation snapshots are not yet persisted; start a fresh request")
        }
        return try await prepare(
            promptIds: promptIds, config: config, prefillConfig: prefillConfig, logits: logits,
            onProgress: onProgress)
    }

    func advanceBlocks(
        boundaryToken: Int32, limit: Int
    ) async throws -> (tokenIDs: [Int32], backedPrefixCount: Int) {
        let batch = try await advance(boundaryToken: boundaryToken)
        return (batch.tokenIDs, batch.backedPrefixCount)
    }

    var blockPosition: Int { targetPosition }
}

extension DFlashSpeculativeDecoder: BlockSpeculativeDecoding {
    func prepareBlocks(
        promptIds: [Int32], cached: Int, config: GenerationConfig,
        prefillConfig: PrefillRuntimeConfig, logits: MTLBuffer, onProgress: (Int) -> Void
    ) async throws -> Int32 {
        guard fits(promptTokens: promptIds.count) else {
            throw GeneratorError.contextOverflow(
                prompt: promptIds.count, maxNew: 0,
                maxContext: drafter.maxContext - drafter.config.blockSize - 1)
        }
        return try await prepare(promptIds: promptIds, cached: cached, onProgress: onProgress)
    }

    func advanceBlocks(
        boundaryToken: Int32, limit: Int
    ) async throws -> (tokenIDs: [Int32], backedPrefixCount: Int) {
        try await advance(boundaryToken: boundaryToken, limit: limit)
    }

    var blockPosition: Int { runner.continuationPosition }
}

private func runBlockSpeculativeCompletion(
    decoder: any BlockSpeculativeDecoding,
    tokenizer: GFTokenizer,
    promptIds: [Int32],
    config: GenerationConfig,
    scratch: RawCompletionScratch,
    prefillConfig: PrefillRuntimeConfig,
    start: RawCompletionStart,
    shouldStop: () -> Bool,
    onProgress: (RawDecodeProgress) -> Void
) async throws -> RawDecodeResult {
    try config.validate()
    guard config.isPureGreedy else { throw StreamingMTPError.greedyOnly }
    guard !promptIds.isEmpty else { throw GeneratorError.emptyPrompt }
    let cached: Int
    switch start {
    case .reset: cached = 0
    case .resume(let count): cached = count
    }

    let prefillStart = Date()
    var boundary = try await decoder.prepareBlocks(
        promptIds: promptIds,
        cached: cached,
        config: config,
        prefillConfig: prefillConfig,
        logits: scratch.logits
    ) { done in
        onProgress(.prefill(done: done, total: promptIds.count))
    }
    let decodeStart = Date()
    let prefillSeconds = decodeStart.timeIntervalSince(prefillStart)
    traceDecodeStartMemory(promptTokens: promptIds.count)

    var detok = GFDetokenizer(tokenizer: tokenizer)
    var stopMatcher = StreamingStopMatcher(stops: config.stopStrings)
    var generated = 0
    var reason: StopReason = .maxTokens
    var backedHistory = promptIds
    var uncommitted: [Int32] = []
    var pending: [(token: Int32, backed: Bool)] = [(boundary, false)]
    var toolCallMarkers = ToolCallMarkerCounter()

    decodeLoop: while true {
        while !pending.isEmpty {
            try Task.checkCancellation()
            let item = pending.removeFirst()
            boundary = item.token
            generated += 1
            // Mirrors the scalar loop: `uncommitted` holds the last emitted
            // token iff advance has not yet committed it to the target KV
            // (R10). A token reported backed by the batch is already in the
            // KV, so it never sits uncommitted.
            uncommitted = item.backed ? [] : [item.token]
            toolCallMarkers.observe(
                item.token,
                start: tokenizer.toolCallStartID,
                end: tokenizer.toolCallEndID)

            if !config.ignoreStopTokens,
                tokenizer.stopTokenIDs.contains(item.token)
                    || config.extraStopTokens.contains(item.token)
            {
                // Same classification as the scalar loop above.
                if item.token == tokenizer.endOfTurnID {
                    reason = toolCallMarkers.isCompleteToolTurn ? .toolCalls : .endOfTurn
                } else {
                    reason = .eos
                }
                let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
                if !tail.isEmpty { onProgress(.tail(tail)) }
                break decodeLoop
            }
            let visible = stopMatcher.push(try detok.push(item.token))
            onProgress(.token(index: generated - 1, id: item.token, delta: visible))
            let hitStop = stopMatcher.isStopped || shouldStop()
            let hitMax = generated >= config.maxNewTokens
            if hitStop || hitMax {
                let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
                if !tail.isEmpty { onProgress(.tail(tail)) }
                if hitStop {
                    reason = stopMatcher.isStopped ? .stopString : .external
                } else {
                    reason = .maxTokens
                }
                break decodeLoop
            }
        }

        // The boundary is reported backed only after the advance that commits
        // it to the target KV succeeds (R10): "reported backed" strictly means
        // "committed by a completed advance", so the final boundary token is
        // always accounted for in `kvBackedTokenIDs`.
        let batch = try await decoder.advanceBlocks(
            boundaryToken: boundary, limit: config.maxNewTokens - generated)
        backedHistory.append(boundary)
        pending = batch.tokenIDs.enumerated().map { index, token in
            (token, index < batch.backedPrefixCount)
        }
        if batch.backedPrefixCount > 0 {
            backedHistory.append(contentsOf: batch.tokenIDs.prefix(batch.backedPrefixCount))
        }
    }

    return RawDecodeResult(
        prefillTokens: promptIds.count,
        cachedPromptTokens: cached,
        computedPrefillTokens: promptIds.count - cached,
        prefillSeconds: prefillSeconds,
        newTokens: generated,
        decodeSeconds: Date().timeIntervalSince(decodeStart),
        reason: reason,
        kvPosition: decoder.blockPosition,
        kvBackedTokenIDs: backedHistory,
        uncommittedBoundaryTokenIDs: uncommitted)
}

/// `EMONE_ANE_MEMORY_TRACE=1`: the other end of the TT-004 question.
/// Whatever the ANE's E5RT arena was, is it still resident once decode begins?
/// Compare this line between an ANE-prefilled run and a GPU-prefilled one.
private func traceDecodeStartMemory(promptTokens: Int) {
    guard ProcessInfo.processInfo.environment["EMONE_ANE_MEMORY_TRACE"] == "1" else { return }
    FileHandle.standardError.write(
        Data(
            String(
                format: "[ane-mem] decode-start footprint=%.1f MiB prompt=%d tok\n",
                ProcessMemory.physFootprintMiB(), promptTokens
            ).utf8))
}

/// Samples one token id.
///
/// `timing` is the runner whose `EMONE_KERNEL_STATS` timeline this command
/// buffer joins, when the producer is one. Without it the sampler's GPU span
/// is invisible to the role summary *and* to the gap accounting, so it lands
/// inside the `head_logits->embed` transition and inflates what reads as idle.
/// That is not hypothetical: it hid a 15.45 ms/token Top-K kernel until the
/// gap was traced by hand.
private func sampleOnce(
    scratch: RawCompletionScratch, context: MetalContext,
    history: [Int32], config: GenerationConfig, position: Int,
    timing: RealForwardRunner? = nil
) throws -> Int32 {
    guard let cb = context.queue.makeCommandBuffer() else {
        throw ModelError.residentBufferWrapFailed
    }
    try scratch.sampler.sample(
        commandBuffer: cb, logits: scratch.logits, probs: scratch.probs,
        history: history, config: config, position: position,
        outToken: scratch.outToken)
    cb.commitEncoded()
    cb.waitUntilCompleted()
    timing?.recordKernelGPU(role: "sample", cb)
    if ProcessInfo.processInfo.environment["EMONE_LOGIT_TRACE"] == "1" {
        // The top-2 of this step's raw head output, for engine-agreement work
        // (TT-002): greedy argmax alone hides *how close* the decision was, and
        // a 4-bit install can lose a near-tie on one engine and not the other.
        // The head writes the logits buffer on any path that is not the fused
        // greedy one, which is what the servers build; a fused-head CLI run
        // would print a stale row, so the callers that need this pass
        // `forceLogitsHead`. Costs one linear scan of the vocabulary.
        let vocab = scratch.headVocab
        let row = scratch.logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var first = -Float.greatestFiniteMagnitude
        var second = first
        var firstID = 0
        var secondID = 0
        for index in 0..<vocab {
            let value = Float(row[index])
            if value > first {
                second = first
                secondID = firstID
                first = value
                firstID = index
            } else if value > second {
                second = value
                secondID = index
            }
        }
        let chosen = Int(scratch.outToken.contents().load(as: UInt32.self))
        FileHandle.standardError.write(
            Data(
                String(
                    format: "[logit] pos=%d chosen=%d top1=%d:%.4f top2=%d:%.4f margin=%.4f\n",
                    position, chosen, firstID, first, secondID, second, first - second
                ).utf8))
    }
    // Read after completion, while the row max is still the one this dispatch
    // wrote. A row with no finite logit leaves the sampler's in-range fallback
    // in `outToken`; returning it would report a broken model as a valid token,
    // and the generation would then feed that token back and loop on it.
    guard scratch.sampler.lastRowHadFiniteLogit else {
        throw GeneratorError.degenerateLogitsRow
    }
    return try validatedToken(
        scratch.outToken.contents().load(as: UInt32.self),
        vocab: scratch.sampler.vocab)
}

/// Checks a sampled id against the vocabulary before anything uses it.
///
/// The sampler's contract is an in-range id and its tests pin that, but an
/// out-of-range one has been seen intermittently under full-suite GPU load and
/// never identified. A token id indexes the embedding table and extends the KV
/// history, so an unchecked one is silent corruption exactly like the traps this
/// audit converted into reports; this makes it a named error instead, with the
/// id in it, so the next occurrence identifies itself.
func validatedToken(_ raw: UInt32, vocab: Int) throws -> Int32 {
    guard raw < UInt32(vocab) else {
        throw GeneratorError.samplerReturnedOutOfRangeToken(id: raw, vocab: vocab)
    }
    return Int32(bitPattern: raw)
}

/// The capture boundaries `runRawCompletion` will actually split at, ascending.
///
/// A boundary survives only if it lies strictly inside the uncached range and a
/// whole number of chunks past the previous surviving boundary (or `start`),
/// which is what keeps the split prefill identical to one call. Ascending, so
/// each split extends from where the last one stopped and every requested
/// boundary is captured, not just the deepest.
///
/// `anchor`, when it is one of `boundaries`, survives whether aligned or not:
/// the caller has decided that checkpoint is worth one extra partial chunk
/// pass. Boundaries past it then count whole chunks from the anchor, because
/// that is where the next call's spans start.
func capturePositions(
    _ boundaries: [Int], from start: Int, promptCount: Int, chunkTokens: Int,
    anchor: Int? = nil
) -> [Int] {
    guard chunkTokens > 0 else { return [] }
    var kept: [Int] = []
    var last = start
    for boundary in Set(boundaries).sorted() where boundary > start && boundary < promptCount {
        if boundary == anchor || (boundary - last) % chunkTokens == 0 {
            kept.append(boundary)
            last = boundary
        }
    }
    return kept
}

/// The line a skipped frontier capture logs. Over the ceiling is the common
/// case past a long context: the deepest rung of the ladder is the largest
/// state, and the shallower rungs below it may still fit.
func frontierCaptureSkippedLine(position: Int, error: any Error) -> String {
    if case InferenceStateSnapshotError.exceedsLimit(let bytes, let limit) = error {
        return "Emone prompt_cache frontier_skipped reason=over_cap tokens=\(position) "
            + "state_bytes=\(bytes) limit_bytes=\(limit)\n"
    }
    return "Emone prompt_cache frontier_skipped reason=capture_failed tokens=\(position) "
        + "error=\(error)\n"
}
