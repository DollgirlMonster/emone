import Foundation
import Metal
import Synchronization

/// Canonical sampling defaults. The bare constants are the house values; a
/// family whose model card specifies otherwise overrides them in `forFamily`,
/// because shipping a model at settings its authors did not intend is a
/// quality decision disguised as a default.
public enum GenerationDefaults {
    public static let temperature: Float = 0.6
    public static let topK = 20
    public static let topP: Float = 0.95
    public static let presencePenalty: Float = 0
    /// Min-p is zero in every shipped row, which means the filter is off. The
    /// engine does not implement a min-p filter yet, so `validate` refuses a
    /// non-zero value rather than silently sampling as if it were zero.
    public static let minP: Float = 0

    public struct Sampling: Sendable, Equatable {
        public var temperature: Float
        public var topK: Int
        public var topP: Float
        public var minP: Float
        /// OpenAI presence penalty: subtracted from the logit of every id the
        /// history already contains, once per distinct id.
        public var presencePenalty: Float
        public init(
            temperature: Float, topK: Int, topP: Float,
            minP: Float = GenerationDefaults.minP,
            presencePenalty: Float = GenerationDefaults.presencePenalty
        ) {
            self.temperature = temperature
            self.topK = topK
            self.topP = topP
            self.minP = minP
            self.presencePenalty = presencePenalty
        }
    }

    public static let house = Sampling(
        temperature: temperature,
        topK: topK, topP: topP)

    /// Qwen3.8-Flash-Next publishes **two** rows, because the checkpoint is
    /// specified with different sampling inside and outside thinking mode.
    /// Thinking is the card's default; instruct (non-thinking) raises the
    /// penalty on repetition.
    public static let qwen38Thinking = Sampling(
        temperature: 1.0, topK: topK,
        topP: 0.95)
    public static let qwen38Instruct = Sampling(
        temperature: 0.7, topK: topK,
        topP: 0.80, presencePenalty: 1.5)

    /// Defaults for a family, used wherever the caller did not ask for a value.
    /// An explicit request always wins -- this only fills the gap.
    ///
    /// Qwen3.8 keeps the thinking row here for callers that have no mode to
    /// give; a caller that knows the request's thinking mode must use
    /// `forFamily(_:thinking:)`.
    public static func forFamily(_ family: ModelFamily) -> Sampling {
        switch family {
        case .qwen38flash, .qwen38flashMTP:
            return qwen38Thinking
        case .qwen35Dense:
            // Qwen 3.5 is a Qwen 3.6-lineage card: 0.6 / top-p 0.95.
            return Sampling(temperature: 0.6, topK: topK, topP: 0.95)
        default:
            return house
        }
    }

    /// The family's row for the mode the request will actually run in.
    public static func forFamily(_ family: ModelFamily, thinking: Bool) -> Sampling {
        switch family {
        case .qwen38flash, .qwen38flashMTP:
            return thinking ? qwen38Thinking : qwen38Instruct
        default:
            return forFamily(family)
        }
    }
}

/// Generation knobs threaded from the caller through the `Generator` into the
/// sampler. Pure value type; one per `generate(...)` call.
///
/// Canonical home is here (the sampler is the primary consumer); `Generator`
/// reuses the same type rather than redeclaring it.
public struct GenerationConfig: Sendable {
    public var maxNewTokens: Int = 256
    public var temperature: Float = GenerationDefaults.temperature
    public var topK: Int? = GenerationDefaults.topK
    public var topP: Float? = GenerationDefaults.topP
    /// OpenAI-compatible presence penalty: subtracted once from the logit of
    /// every id the history already contains. Zero is neutral.
    public var presencePenalty: Float = GenerationDefaults.presencePenalty
    /// Min-p filter threshold. Zero means off, which is every shipped row; a
    /// non-zero value is refused by `validate` until the filter is implemented.
    public var minP: Float = GenerationDefaults.minP
    public var repetitionPenalty: Float = 1.0
    public var seed: UInt64?  // nil = nondeterministic
    public var stopStrings: [String] = []
    public var extraStopTokens: Set<Int32> = []
    /// Benchmarks only (the CLI's `--ignore-eos`): keep generating through stop
    /// tokens so a decode measurement always covers `maxNewTokens`, instead of
    /// however long the model's answer happens to be. Stop strings still apply.
    public var ignoreStopTokens: Bool = false
    /// A grammar the sampled tokens must stay inside, when the request asked
    /// for structured output. Nil -- the only value every caller but the
    /// server's JSON modes uses -- means the whole vocabulary is available and
    /// generation is bit-identical to what it was before constraints existed.
    ///
    /// The constraint is stateful and is advanced by the decode loop, once per
    /// generated token; see `JSONConstraint`.
    public var constraint: JSONConstraint?
    /// Report each generated token's log-probability, with this many of the
    /// most likely alternatives (0...`LogprobReader.maximumTop`). Nil, the
    /// default, reads nothing: generation is exactly what it was without it.
    /// See `TokenLogprob` for which distribution this is.
    public var logprobs: Int?

    public init(
        maxNewTokens: Int = 256,
        temperature: Float = GenerationDefaults.temperature,
        topK: Int? = GenerationDefaults.topK,
        topP: Float? = GenerationDefaults.topP,
        presencePenalty: Float = GenerationDefaults.presencePenalty,
        minP: Float = GenerationDefaults.minP,
        repetitionPenalty: Float = 1.0,
        seed: UInt64? = nil,
        stopStrings: [String] = [],
        extraStopTokens: Set<Int32> = [],
        constraint: JSONConstraint? = nil
    ) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.presencePenalty = presencePenalty
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.stopStrings = stopStrings
        self.extraStopTokens = extraStopTokens
        self.constraint = constraint
    }

    public func validate() throws {
        guard maxNewTokens > 0 else {
            throw GeneratorError.invalidGenerationConfig(
                "maxNewTokens must be greater than zero")
        }
        guard temperature.isFinite, temperature >= 0 else {
            throw GeneratorError.invalidGenerationConfig(
                "temperature must be finite and nonnegative")
        }
        if let topK, !(1...256).contains(topK) {
            throw GeneratorError.invalidGenerationConfig(
                "topK must be between 1 and 256")
        }
        if let topP, !topP.isFinite || topP <= 0 || topP > 1 {
            throw GeneratorError.invalidGenerationConfig(
                "topP must be greater than zero and at most one")
        }
        // The only float the sampler divides by. At 0 the penalty pass computes
        // `z / 0` (+infinity), and below 1 it *multiplies* the repeated logit,
        // so a penalty under one rewards repetition -- the opposite of the flag.
        // Every production entry point checks this separately; a library caller
        // that went through `validate` alone did not.
        guard repetitionPenalty.isFinite, repetitionPenalty >= 1 else {
            throw GeneratorError.invalidGenerationConfig(
                "repetitionPenalty must be finite and at least one")
        }
        guard presencePenalty.isFinite else {
            throw GeneratorError.invalidGenerationConfig(
                "presencePenalty must be finite")
        }
        if let logprobs, !(0...LogprobReader.maximumTop).contains(logprobs) {
            throw GeneratorError.invalidGenerationConfig(
                "logprobs must be between 0 and \(LogprobReader.maximumTop)")
        }
        guard minP.isFinite, minP >= 0, minP < 1 else {
            throw GeneratorError.invalidGenerationConfig(
                "minP must be at least zero and below one")
        }
        guard minP == 0 else {
            throw GeneratorError.invalidGenerationConfig(
                "minP is not implemented; every published row uses zero")
        }
        if temperature > 0, topK == nil, let topP, topP < 1 {
            throw GeneratorError.invalidGenerationConfig(
                "topP below one requires topK; full-vocabulary nucleus sampling is not implemented")
        }
    }

}

/// Which path a `sample(...)` call took.
enum SamplePath: Sendable, Equatable {
    case greedyGPU
    case gpuSampled
    case hostPenalty
}

/// Which Top-K implementation serves a `1...64` sampled request.
///
/// `tiled` is production: a three-stage reduction that keeps the top 64 of
/// every 1,024-entry tile, so the whole vocabulary reaches one final tile in
/// three dispatches. `generic` forces the older single-threadgroup kernel that
/// extracts Top-K in k full vocabulary passes.
///
/// The two are required to agree token-for-token — `SampleTopK64Tests` pins
/// that across k, temperature, and seed — so this exists to measure the
/// difference, not to choose behavior. It is the control arm that made the
/// +30.07% (4-bit) / +11.36% (8-bit) qualification an interleaved same-binary
/// A/B instead of a comparison against a separately-built baseline.
public enum RuntimeSamplerPath: String, Codable, Sendable {
    case tiled
    case generic

    public static func environmentValue(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> RuntimeSamplerPath {
        guard let raw = environment["EMONE_SAMPLER_PATH"] else { return .tiled }
        guard let value = RuntimeSamplerPath(rawValue: raw) else {
            throw GeneratorError.invalidSamplerPath(raw)
        }
        return value
    }
}

/// Turns `GenerationConfig` + a logits buffer into one token id, staying
/// GPU-resident wherever the kernels allow.
///
/// The built `sample` kernel already does temperature / top-k / top-p / seeded
/// draw / greedy argmax on GPU reading softmaxed probs, so this type's job is:
/// (1) run the softcap+softmax front-end (`logit_softcap_softmax`), (2) apply
/// repetition penalty — the one policy that needs `history` random access — as
/// a single in-place CPU pass over the (shared) logits before the front-end,
/// and (3) derive a per-position seed so a fixed `seed` is reproducible across
/// token positions.
///
/// The chosen id lands in a 1-element UInt32 buffer. The generation loop reads
/// that value after the command buffer completes.
///
/// Truncation follows mlx-lm's sampler order: Top-P is computed from the
/// model's full probability distribution, Top-K caps that surviving set, and
/// temperature is applied only to the final categorical draw.
final class Sampler {
    private let softcap: LogitSoftcapSoftmax
    private let softcapTiled: LogitSoftcapSoftmaxTiled?
    private let sampleKernel: Sample
    private let topK64Kernel: SampleTopK64
    private let samplerPath: RuntimeSamplerPath
    let vocab: Int
    let logitSoftcap: Float

    /// Incremental repetition-penalty history (R25): id -> occurrence count,
    /// carried across `sample` calls within one generation. The penalty is
    /// applied once per distinct id (HF convention), so the counts themselves
    /// are bookkeeping; the dict replaces the per-token `Set(history)` build.
    private var penaltyFrequency: [Int32: Int] = [:]
    /// Whether the current generation's prompt has been folded into
    /// `penaltyFrequency` yet.
    private var penaltyHistorySeeded = false
    /// How many ids of the caller's history have been folded into
    /// `penaltyFrequency`. The incremental path uses it to fold exactly the ids
    /// appended since the last call.
    private var penaltyHistoryCount = 0

    /// Monotonic counter combined with the clock so two samples in the same
    /// nanosecond still draw distinct non-deterministic seeds (R34).
    private static let nondeterministicSeedCounter = Atomic<UInt64>(0)

    /// Which front-end the last `sample` encoded, so `lastRowHadFiniteLogit`
    /// reads the buffer the GPU actually wrote. Reading at encode time would
    /// return the constructor's sentinel: the dispatch has not run yet.
    private enum FrontEnd { case singleThreadgroup, tiled }
    private var lastFrontEnd: FrontEnd = .singleThreadgroup

    init(
        context: MetalContext, vocab: Int = 262_144,
        logitSoftcap: Float = 30.0
    ) throws {
        self.softcap = try LogitSoftcapSoftmax(context: context)
        self.softcapTiled = try LogitSoftcapSoftmaxTiled(context: context, vocab: vocab)
        self.sampleKernel = try Sample(context: context)
        self.topK64Kernel = try SampleTopK64(context: context, vocab: vocab)
        self.samplerPath = try RuntimeSamplerPath.environmentValue()
        self.vocab = vocab
        self.logitSoftcap = logitSoftcap
    }

    /// Encode the sampler onto `commandBuffer`. `logits` is FP16 [vocab],
    /// post-lm_head and pre-softcap, in a `.storageModeShared` buffer (the
    /// repetition-penalty path edits it in place). `probs` is a preallocated
    /// FP16 [vocab] scratch. `outToken` holds one UInt32. `position` indexes the
    /// per-position seed advance. Returns the path taken.
    @discardableResult
    func sample(
        commandBuffer: MTLCommandBuffer,
        logits: MTLBuffer,
        probs: MTLBuffer,
        history: [Int32],
        config: GenerationConfig,
        position: Int,
        outToken: MTLBuffer
    ) throws -> SamplePath {
        let v = UInt32(vocab)

        let appliedPenalty =
            (config.repetitionPenalty != 1.0
                || config.presencePenalty != 0) && !history.isEmpty
        if appliedPenalty {
            applyPenaltiesInPlace(
                logits: logits,
                history: history,
                repetition: config.repetitionPenalty,
                presence: config.presencePenalty)
        }
        // Structured output: floor every token the grammar no longer accepts,
        // in the shared logits buffer, before the softcap+softmax front-end
        // reads it. The write is host-side and the buffer is the previous
        // token's, already completed, so this is the same safe moment the
        // repetition penalty uses. The constraint is advanced by the decode
        // loop once the token it is about to allow has actually been chosen.
        if let constraint = config.constraint {
            let mask = constraint.allowedMask()
            guard !mask.isEmpty else { throw GeneratorError.constrainedDecodeStalled }
            mask.apply(
                toLogits: logits.contents().bindMemory(to: Float16.self, capacity: vocab),
                count: vocab)
        }
        try encodeProbabilities(commandBuffer: commandBuffer, logits: logits, probs: probs)

        let isGreedy = config.temperature == 0
        let seed = Self.seedFor(config: config, position: position)
        // The tiled reduction serves every k it can reconstruct from a
        // top-64-per-tile stage 1, which is all of 1...64 — not just 64. The
        // production default is Top-K 20, so gating on `== 64` sent every
        // shipped token to the generic kernel instead, and that kernel takes
        // k full passes over a 262,144-entry vocabulary from a single
        // 256-thread threadgroup. Measured at the published 4-bit profile,
        // widening this gate is worth 16.656 -> 21.454 tok/s (+28.8%), with
        // the head_logits->embed gap falling from 15.45 ms to 1.41 ms/token.
        // k > 64, k == 0 (top-k disabled, k becomes 256), and greedy stay on
        // the generic path, which remains the reference implementation.
        if samplerPath == .tiled,
            config.temperature > 0,
            let requestedK = config.topK,
            (1...64).contains(requestedK)
        {
            try topK64Kernel.encode(
                commandBuffer: commandBuffer,
                probs: probs,
                outToken: outToken,
                temperature: config.temperature,
                topP: config.topP ?? 1.0,
                seed: seed,
                topK: UInt32(requestedK))
        } else {
            try sampleKernel.encode(
                commandBuffer: commandBuffer,
                probs: probs, outToken: outToken, v: v,
                temperature: isGreedy ? 0.0 : config.temperature,
                topK: UInt32(config.topK ?? 0),
                topP: config.topP ?? 1.0,
                seed: seed,
                position: UInt32(position))
        }

        if appliedPenalty { return .hostPenalty }
        return isGreedy ? .greedyGPU : .gpuSampled
    }

    /// Whether the row the last `sample` ran on carried at least one finite
    /// logit. Valid once that command buffer has completed.
    ///
    /// `false` means the softmax wrote an all-zero probability row, so the id
    /// this sample returned is the kernel's in-range fallback and not an answer
    /// drawn from a distribution. The kernels keep that fallback on purpose --
    /// it is the invariant that keeps an out-of-range id out of the vocabulary
    /// -- so the emptiness has to be reported by whoever can see it, which is
    /// here. `softcap_value` already stops one NaN logit from emptying the row;
    /// this catches the row where every logit is NaN, which no folding in the
    /// kernel can turn into a distribution.
    var lastRowHadFiniteLogit: Bool {
        switch lastFrontEnd {
        case .singleThreadgroup: return softcap.rowMax.isFinite
        case .tiled: return softcapTiled?.rowMax.isFinite ?? true
        }
    }

    /// The softcap+softmax front-end `sample` runs, alone: the FP16
    /// probabilities its kernels read, for a caller that takes the greedy
    /// argmax of several rows itself (a speculative verify block).
    func encodeProbabilities(
        commandBuffer: MTLCommandBuffer, logits: MTLBuffer, probs: MTLBuffer
    ) throws {
        let v = UInt32(vocab)
        // The tiled front-end follows the same path selection as the Top-K
        // half: `generic` forces the single-threadgroup pair so an A/B
        // measures both halves of the sampler, not one.
        if samplerPath == .tiled, let softcapTiled {
            try softcapTiled.encode(
                commandBuffer: commandBuffer,
                logits: logits, probs: probs, v: v,
                softcap: logitSoftcap)
            lastFrontEnd = .tiled
        } else {
            try softcap.encode(
                commandBuffer: commandBuffer,
                logits: logits, probs: probs, v: v,
                softcap: logitSoftcap)
            lastFrontEnd = .singleThreadgroup
        }
    }

    // MARK: - Repetition penalty (host, in place)

    /// HF convention: for each token id seen in `history`, a positive logit is
    /// divided by `penalty`, a negative logit multiplied. Edits the shared
    /// `logits` buffer in place — no full-buffer copy, only the unique history
    /// entries are touched.
    ///
    /// The penalty must act on the POST-softcap logit (HF applies it to the
    /// model's output logits). For architectures with a logit softcap the raw
    /// logits can reach deep into tanh saturation, where dividing the raw value
    /// by 1.1 moves the capped logit by ~nothing — the penalty silently no-ops
    /// on exactly the high-confidence tokens that form repetition loops. So:
    /// softcap the raw value, penalize, and invert through atanh so the
    /// downstream softcap+softmax kernel reproduces the penalized capped logit.
    /// (Qwen 3.6 has no logit softcap, so the 0.0 branch is the production
    /// path.)
    ///
    /// Incremental history (R25): the first call of a generation folds the
    /// prompt into `penaltyFrequency`; each later call only adds the single
    /// token appended since the last call (the history's last element). The
    /// logit edit still runs for every distinct id every call because the
    /// logits buffer is fresh per token.
    /// Both history-reading penalties, in one pass over the shared logits.
    ///
    /// `repetition` is the HF-style multiplicative penalty; `presence` is the
    /// OpenAI-style additive one, subtracted once per distinct id. They share
    /// the frequency table and the host-side window before the softcap front
    /// end, so applying them together costs one walk of the table rather than
    /// two. Both work inside the softcap's space, which is where the repeated
    /// logit already lived for the repetition penalty.
    private func applyPenaltiesInPlace(
        logits: MTLBuffer,
        history: [Int32],
        repetition: Float,
        presence: Float
    ) {
        if !penaltyHistorySeeded {
            for id in history where id >= 0 && Int(id) < vocab {
                penaltyFrequency[id, default: 0] += 1
            }
            penaltyHistorySeeded = true
            penaltyHistoryCount = history.count
        } else if history.count > penaltyHistoryCount {
            // Every id appended since the last call, not just the final one.
            // Folding only `history.last` was correct for the one production
            // caller, which appends exactly one token between samples — but a
            // speculative path that appends two would silently fold one, and the
            // repetition penalty is what keeps a decode loop from repeating
            // itself. For that caller this is the same single id as before.
            for id in history[penaltyHistoryCount...]
            where id >= 0 && Int(id) < vocab {
                penaltyFrequency[id, default: 0] += 1
            }
            penaltyHistoryCount = history.count
        } else if history.count < penaltyHistoryCount {
            // The caller replaced the history rather than appending to it, so the
            // frequency table describes a sequence that is no longer in the
            // buffer. `resetPenaltyHistory` is the supported way to say this; a
            // table that still penalizes absent ids is a quieter wrong answer than
            // a re-seed, so re-seed.
            penaltyFrequency.removeAll(keepingCapacity: true)
            for id in history where id >= 0 && Int(id) < vocab {
                penaltyFrequency[id, default: 0] += 1
            }
            penaltyHistoryCount = history.count
        }

        let ptr = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        let limit = logitSoftcap * 0.9999
        for (id, _) in penaltyFrequency {
            guard id >= 0 && Int(id) < vocab else { continue }
            let i = Int(id)
            var value = Float(ptr[i])
            if repetition != 1.0 {
                if logitSoftcap > 0 {
                    let capped = logitSoftcap * tanhf(value / logitSoftcap)
                    // A saturated negative logit times the penalty can leave the
                    // softcap's open interval; clamp inside it so atanh stays
                    // finite.
                    let scaled = capped > 0 ? capped / repetition : capped * repetition
                    value = logitSoftcap * atanhf(max(min(scaled, limit), -limit) / logitSoftcap)
                } else {
                    value = value > 0 ? value / repetition : value * repetition
                }
            }
            if presence != 0 {
                if logitSoftcap > 0 {
                    let capped = logitSoftcap * tanhf(value / logitSoftcap)
                    value =
                        logitSoftcap
                        * atanhf(max(min(capped - presence, limit), -limit) / logitSoftcap)
                } else {
                    value -= presence
                }
            }
            ptr[i] = Float16(value)
        }
    }

    /// Clear the incremental penalty history. The scratch sampler outlives a
    /// single generation, so the caller resets it at the start of each one.
    func resetPenaltyHistory() {
        penaltyFrequency.removeAll(keepingCapacity: true)
        penaltyHistorySeeded = false
        penaltyHistoryCount = 0
    }

    // MARK: - Seed

    /// Deterministic per-position seed when `config.seed != nil` so a fixed seed
    /// reproduces across token positions; clock-derived (non-zero) otherwise.
    /// xorshift64 in the kernel has a fixed point at 0, so we never emit 0.
    static func seedFor(config: GenerationConfig, position: Int) -> UInt64 {
        if let s = config.seed {
            let mixed = Self.splitmix64(s &+ UInt64(bitPattern: Int64(position)))
            return mixed == 0 ? 0x9E37_79B9_7F4A_7C15 : mixed
        }
        var t = timespec()
        clock_gettime(CLOCK_MONOTONIC, &t)
        // Combine the clock with a monotonic counter (R34) so two samples in
        // the same nanosecond still draw distinct seeds.
        let counter = Self.nondeterministicSeedCounter
            .wrappingAdd(1, ordering: .relaxed).newValue
        let raw =
            (UInt64(bitPattern: Int64(t.tv_nsec)) &+ counter) &* 0x9E37_79B9_7F4A_7C15
            &+ UInt64(bitPattern: Int64(t.tv_sec))
        return raw == 0 ? 0x9E37_79B9_7F4A_7C15 : raw
    }

    private static func splitmix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
