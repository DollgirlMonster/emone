import Foundation
import Metal

/// The DFlash speculative loop for one sequence: a target runner armed with
/// a speculative block session (`EMONE_VERIFY_ROWS=1`, every routed expert
/// resident) and a block drafter over it. Driven like `StreamingMTPDecoder`:
/// `prepare` prefills the prompt, handing the drafter its features, and
/// returns the greedy pick after it; each `advance` commits the last token
/// emitted and returns the tokens one step yields.
///
/// A step is either a pass or a plain one. A pass drafts a block after the
/// boundary token, verifies a prefix of it on decode's arithmetic (EVICT picks
/// how long, from the drafter's probabilities and the costs learnt so far;
/// one row is a plain decode step), keeps the drafts the target confirmed,
/// and rolls back the rest. While drafting has lately cost more per token
/// than a plain step, the loop steps aside and decodes plainly
/// (`DFlashStepAside`). Every token is the one greedy decode would emit, so
/// the output is plain greedy decode's.
public final class DFlashSpeculativeDecoder: LogitProducer,
    /// unchecked-invariant: wraps one RealForwardRunner (and its drafter) and
    /// is driven by one task at a time, inheriting the runner's
    /// exclusive-ownership rule.
    @unchecked Sendable
{
    /// How many rows a pass verifies: EVICT's choice, or always `k`.
    public enum Policy: Equatable, Sendable {
        case evict
        case block(Int)
    }

    public struct Settings: Equatable, Sendable {
        public var policy: Policy = .evict
        /// The most rows a pass verifies (2 ... 16).
        public var maxRows = 16
        /// Step aside to plain decode while drafting loses.
        public var stepAside = true
        /// Plain decode steps each reply starts with before its first
        /// draft: a reply of a few tokens ("Yes", a name) ends before a pass
        /// could pay for itself, and on a long one they cost a few
        /// milliseconds.
        public var plainStart = 4
        /// Every step a full pass of `maxRows` rows that keeps only the
        /// target's pick after the boundary token, as a plain step would:
        /// how many drafts a pass would keep at every position, for studying
        /// when drafting pays (`Trace`). Slow; the tokens are still plain
        /// greedy decode's.
        public var oracle = false

        public init() {}
    }

    /// One step, for `onTrace`.
    public struct Trace: Sendable {
        public enum Kind: String, Sendable {
            /// A verified pass.
            case pass
            /// A pass that took one row (or could not verify exactly): a
            /// plain step after the draft.
            case decode
            /// A plain step without a draft.
            case aside
            /// `Settings.oracle`'s pass, keeping one token.
            case oracle
        }

        public var kind: Kind
        /// The boundary token's position.
        public var position: Int
        public var rows: Int
        /// Drafts the target confirmed (a pass keeps one more token).
        public var accepted: Int
        public var draftMs: Double
        /// The verify and commit, or the decode step.
        public var stepMs: Double
        /// The drafter's probability of each draft, in order.
        public var draftProbs: [Float]
        /// The target's probability of its own pick after each row it kept
        /// (an oracle pass: after every row).
        public var targetProbs: [Float]
    }

    /// What the steps so far did (since the decoder was made).
    public struct Stats: Equatable, Sendable {
        public var passes = 0
        public var verifyPasses = 0
        public var rows = 0
        public var draftNanos: UInt64 = 0
        public var verifyNanos: UInt64 = 0
        public var commitNanos: UInt64 = 0
        public var decodeNanos: UInt64 = 0
        /// Plain steps taken at the start of a reply, while stepping aside,
        /// or past the drafter's context (not passes).
        public var asideSteps = 0
        public var asideNanos: UInt64 = 0
        /// Verify blocks refused because they could not run exactly.
        public var inexactFallbacks = 0
        /// Where `prepare`'s time went: resetting the target or setting up
        /// a resume (the step gate's wait included), the target's prefill
        /// spans with their feature capture, the drafter taking each span but
        /// the last, and the pick after the prompt.
        public var prepareSetupNanos: UInt64 = 0
        public var prepareSpanNanos: UInt64 = 0
        public var prepareContextNanos: UInt64 = 0
        public var preparePickNanos: UInt64 = 0

        public init() {}

        /// The counts since `earlier`.
        public func since(_ earlier: Stats) -> Stats {
            var d = Stats()
            d.passes = passes - earlier.passes
            d.verifyPasses = verifyPasses - earlier.verifyPasses
            d.rows = rows - earlier.rows
            d.draftNanos = draftNanos &- earlier.draftNanos
            d.verifyNanos = verifyNanos &- earlier.verifyNanos
            d.commitNanos = commitNanos &- earlier.commitNanos
            d.decodeNanos = decodeNanos &- earlier.decodeNanos
            d.asideSteps = asideSteps - earlier.asideSteps
            d.asideNanos = asideNanos &- earlier.asideNanos
            d.inexactFallbacks = inexactFallbacks - earlier.inexactFallbacks
            d.prepareSetupNanos = prepareSetupNanos &- earlier.prepareSetupNanos
            d.prepareSpanNanos = prepareSpanNanos &- earlier.prepareSpanNanos
            d.prepareContextNanos = prepareContextNanos &- earlier.prepareContextNanos
            d.preparePickNanos = preparePickNanos &- earlier.preparePickNanos
            return d
        }
    }

    public let runner: RealForwardRunner
    public let drafter: DFlashDrafter
    public let prefill: PrefillRuntimeConfig
    public let settings: Settings
    /// The verify-cost table EVICT uses when it doesn't learn (nil: a block
    /// policy, which needs none).
    public let table: VerifyCostTable?
    /// Costs learnt while running, kept across prompts; nil when not learning.
    public private(set) var online: DFlashOnlineCost?
    /// A plain decode step's milliseconds: one row's cost when not learning,
    /// and the prior for it when learning.
    public var decodeMs: Double {
        didSet { online?.decodeMs = decodeMs }
    }
    public private(set) var stats = Stats()
    /// Called after every step with what it did; set, it also reads the
    /// target's confidence in each kept pick back on the host, so the steps
    /// take a little longer.
    public var onTrace: ((Trace) -> Void)?

    private var aside = DFlashStepAside()
    /// The position the next committed token takes.
    public private(set) var position = 0
    /// The tokens at positions `0 ..< position`, in the target's KV, with
    /// their features in the drafter's context or waiting for it: what a
    /// later request may resume on.
    public private(set) var history: [Int32] = []
    /// Feature rows the drafter has not taken yet: what the last step kept.
    private var pendingContext = 0
    /// Passes since the prompt (its first carries one-time costs).
    private var promptPasses = 0
    /// Plain steps still to take before this reply's first draft.
    private var plainStartRemaining = 0

    /// `learnCosts` (with an EVICT policy and a table) learns the costs while
    /// running, the table and `decodeMs` being the prior.
    public init(
        runner: RealForwardRunner, drafter: DFlashDrafter, prefill: PrefillRuntimeConfig,
        settings: Settings = Settings(), table: VerifyCostTable?, decodeMs: Double,
        learnCosts: Bool
    ) {
        self.runner = runner
        self.drafter = drafter
        self.prefill = prefill
        self.settings = settings
        self.table = table
        self.decodeMs = decodeMs
        if learnCosts, settings.policy == .evict, let table {
            online = DFlashOnlineCost(table: table, decodeMs: decodeMs)
        }
    }

    public func reset() {
        runner.reset()
        drafter.reset()
        position = 0
        history = []
        pendingContext = 0
    }

    /// Forgets the sequence after a generation that failed part way, so
    /// nothing resumes on a target or drafter state a half-done pass left.
    public func abandon() async {
        await runner.resetSequence(slot: 0)
        drafter.reset()
        position = 0
        history = []
        pendingContext = 0
    }

    /// Whether the drafter can draft after a prompt of `promptTokens` tokens.
    /// A generation that runs past its context finishes on plain decode
    /// steps (`advance`), so only the prompt has to fit.
    public func fits(promptTokens: Int) -> Bool {
        canDraft(at: promptTokens)
    }

    /// Whether a block drafted after `position` committed tokens fits the
    /// drafter's context.
    func canDraft(at position: Int) -> Bool {
        position + drafter.config.blockSize + 1 <= drafter.maxContext
    }

    /// Whether a request whose prompt is `promptIds`, with the target's KV
    /// holding its first `cached` tokens, can resume there: the drafter has
    /// those same tokens' features (an earlier request here committed them).
    public func canResume(promptIds: [Int32], cached: Int) -> Bool {
        guard cached > 0, cached < promptIds.count, history.count >= cached,
            cached <= drafter.contextCount + pendingContext,
            runner.continuationPosition == cached
        else { return false }
        return history.prefix(cached).elementsEqual(promptIds.prefix(cached))
    }

    /// Callers use `prepare` / `advance`; a lone decode step outside them
    /// would leave the drafter's context behind the target's.
    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        throw SpeculativeBlockError.unsupported("drive the DFlash decoder with prepare/advance")
    }

    /// Prefills `promptIds`, each span's features going to the drafter, and
    /// returns the greedy pick after the prompt: from position 0, or from
    /// `cached` when the target's KV holds the prompt's first `cached` tokens
    /// and `canResume` says the drafter can follow. `onProgress` gets the
    /// positions prefilled so far.
    public func prepare(
        promptIds: [Int32], cached: Int = 0, onProgress: (Int) -> Void = { _ in }
    ) async throws -> Int32 {
        let started = Self.now()
        if cached > 0 {
            guard canResume(promptIds: promptIds, cached: cached) else {
                throw SpeculativeBlockError.unsupported(
                    "the drafter cannot resume this prompt at \(cached)")
            }
            // The last step's kept positions still wait in the feature rows.
            if pendingContext > 0 { try drafter.appendContext(rows: pendingContext) }
            drafter.rewind(to: cached)
            try runner.prepareForContinuation(expectedPosition: cached)
            history.removeLast(history.count - cached)
        } else {
            await runner.resetSequence(slot: 0)
            drafter.reset()
            history = []
        }
        pendingContext = 0
        var done = cached
        var lastSpan = 0
        let setUp = Self.now()
        var spansDone = setUp
        var contextNanos: UInt64 = 0
        let pick = try await runner.prefillCapturingFeatures(
            tokens: promptIds[cached...], startPosition: cached, config: prefill
        ) { [drafter] rows in
            done += rows
            // The last span's features wait in the feature rows for the first
            // draft, so a reply that ends before one never runs the drafter.
            if done < promptIds.count {
                let appending = Self.now()
                try drafter.appendContext(rows: rows)
                contextNanos += Self.now() - appending
            } else {
                lastSpan = rows
            }
            onProgress(done)
            spansDone = Self.now()
        }
        let picked = Self.now()
        stats.prepareSetupNanos += setUp - started
        stats.prepareSpanNanos += spansDone - setUp - contextNanos
        stats.prepareContextNanos += contextNanos
        stats.preparePickNanos += picked - spansDone
        pendingContext = lastSpan
        history.append(contentsOf: promptIds[cached...])
        position = promptIds.count
        aside = DFlashStepAside()
        promptPasses = 0
        plainStartRemaining = settings.plainStart
        return pick
    }

    /// Commits `boundaryToken` (the last token emitted, not yet in the KV)
    /// and returns the tokens one step yields after it, at most `limit` (the
    /// tokens still wanted, at least 1): the first `backedPrefixCount` are in
    /// the KV, the last never is.
    public func advance(
        boundaryToken next: Int32, limit: Int = .max
    ) async throws -> (tokenIDs: [Int32], backedPrefixCount: Int) {
        guard canDraft(at: position) else {
            return ([try await stepPastTheDrafter(after: next)], 0)
        }
        if settings.oracle { return ([try await oracleStep(after: next)], 0) }
        if plainStartRemaining > 0 {
            plainStartRemaining -= 1
            return ([try await asideStep(after: next)], 0)
        }
        if settings.stepAside, aside.takeStep() {
            return ([try await asideStep(after: next)], 0)
        }
        stats.passes += 1
        promptPasses += 1
        let start = position
        let counts = promptPasses > 1
        let headRows: Int
        switch settings.policy {
        case .block(let k): headRows = k - 1
        case .evict: headRows = settings.maxRows - 1
        }
        // Draft, after handing the drafter the positions the last step kept.
        let t0 = Self.now()
        let top = try drafter.appendAndDraft(
            contextRows: pendingContext, lastToken: next, headRows: headRows)
        let draftNanos = Self.now() - t0
        stats.draftNanos += draftNanos
        online?.recordDraft(ms: Self.ms(draftNanos))
        // Never verify more rows than tokens still wanted.
        let rows = min(verifyRows(for: top.map { $0.prob }), max(1, limit))
        stats.rows += rows
        let drafts = top.prefix(rows - 1).map { $0.id }
        let t1 = Self.now()
        var verified: [Int32]?
        if rows > 1 {
            verified = try await runner.verifySpeculativeBlock(
                tokens: [next] + drafts, startPosition: position, config: prefill)
            if verified == nil { stats.inexactFallbacks += 1 }
        }
        guard let picks = verified else {
            // One row, or a block that could not run exactly: a plain decode
            // step, which is decode's by definition.
            let stepStarted = Self.now()
            let pick = try await runner.decodeSpeculativeStep(token: next, position: position)
            let stepNanos = Self.now() - stepStarted
            stats.decodeNanos += stepNanos
            online?.record(rows: 1, ms: Self.ms(stepNanos))
            if counts { recordForAside(tokens: 1, since: t0) }
            position += 1
            history.append(next)
            pendingContext = 1
            trace(
                .decode, at: start, rows: 1, accepted: 0, draftNanos: draftNanos,
                stepNanos: stepNanos, draft: top)
            return ([pick], 0)
        }
        stats.verifyPasses += 1
        let t2 = Self.now()
        let accepted = Self.acceptedDrafts(drafts: drafts, picks: picks)
        try await runner.commitSpeculativeBlock(
            keepRows: accepted + 1, passRows: rows, startPosition: position)
        stats.verifyNanos += t2 - t1
        stats.commitNanos += Self.now() - t2
        let stepNanos = Self.now() - t1
        online?.record(rows: rows, ms: Self.ms(stepNanos))
        if counts { recordForAside(tokens: accepted + 1, since: t0) }
        position += accepted + 1
        history.append(next)
        history.append(contentsOf: drafts.prefix(accepted))
        pendingContext = accepted + 1
        trace(
            .pass, at: start, rows: rows, accepted: accepted, draftNanos: draftNanos,
            stepNanos: stepNanos, draft: top)
        return (Array(drafts.prefix(accepted)) + [picks[accepted]], accepted)
    }

    /// `Settings.oracle`'s step: a pass of `maxRows` rows after `next` that
    /// keeps one row, so the token is the target's pick after `next`.
    private func oracleStep(after next: Int32) async throws -> Int32 {
        let rows = settings.maxRows
        let start = position
        stats.passes += 1
        stats.rows += rows
        let t0 = Self.now()
        let top = try drafter.appendAndDraft(
            contextRows: pendingContext, lastToken: next, headRows: rows - 1)
        let draftNanos = Self.now() - t0
        stats.draftNanos += draftNanos
        let drafts = top.map { $0.id }
        let t1 = Self.now()
        guard
            let picks = try await runner.verifySpeculativeBlock(
                tokens: [next] + drafts, startPosition: position, config: prefill)
        else {
            stats.inexactFallbacks += 1
            let pick = try await runner.decodeSpeculativeStep(token: next, position: position)
            let stepNanos = Self.now() - t1
            stats.decodeNanos += stepNanos
            position += 1
            history.append(next)
            pendingContext = 1
            trace(
                .decode, at: start, rows: 1, accepted: 0, draftNanos: draftNanos,
                stepNanos: stepNanos, draft: top)
            return pick
        }
        let accepted = Self.acceptedDrafts(drafts: drafts, picks: picks)
        try await runner.commitSpeculativeBlock(
            keepRows: 1, passRows: rows, startPosition: position)
        let stepNanos = Self.now() - t1
        // The commit leaves the rows' logits as the verify wrote them.
        let confidence = onTrace == nil ? [] : runner.speculativeTopProbabilities(rows: rows)
        stats.verifyPasses += 1
        stats.verifyNanos += stepNanos
        position += 1
        history.append(next)
        pendingContext = 1
        onTrace?(
            Trace(
                kind: .oracle, position: start, rows: rows, accepted: accepted,
                draftMs: Self.ms(draftNanos), stepMs: Self.ms(stepNanos),
                draftProbs: top.map { $0.prob }, targetProbs: confidence))
        return picks[0]
    }

    /// Hands `onTrace` a step that just ran, with the target's confidence in
    /// the picks it kept (read from the logits it left).
    private func trace(
        _ kind: Trace.Kind, at start: Int, rows: Int, accepted: Int, draftNanos: UInt64,
        stepNanos: UInt64, draft: [(id: Int32, prob: Float)]
    ) {
        guard let onTrace else { return }
        onTrace(
            Trace(
                kind: kind, position: start, rows: rows, accepted: accepted,
                draftMs: Self.ms(draftNanos), stepMs: Self.ms(stepNanos),
                draftProbs: draft.map { $0.prob },
                targetProbs: runner.speculativeTopProbabilities(rows: accepted + 1)))
    }

    /// Rows to verify for a draft whose picks have probabilities `probs`.
    func verifyRows(for probs: [Float]) -> Int {
        switch settings.policy {
        case .block(let k): return k
        case .evict:
            if let online {
                return DFlashEvict.rows(probs: probs, maxRows: settings.maxRows) {
                    online.passMs(rows: $0)
                }
            }
            guard let table else { return 1 }
            return DFlashEvict.rows(probs: probs, maxRows: settings.maxRows) {
                $0 == 1 ? self.decodeMs : table.ms(rows: $0)
            }
        }
    }

    /// One plain decode step at the start of a reply or while stepping
    /// aside. Its features wait in the next free row for the next draft; the
    /// rows go to the drafter early only if they fill.
    private func asideStep(after token: Int32) async throws -> Int32 {
        if pendingContext == drafter.contextRowCapacity {
            try drafter.appendContext(rows: pendingContext)
            pendingContext = 0
        }
        let started = Self.now()
        let pick = try await runner.decodeSpeculativeStep(
            token: token, position: position, featureRow: pendingContext)
        let nanos = Self.now() - started
        stats.asideSteps += 1
        stats.asideNanos += nanos
        online?.record(rows: 1, ms: Self.ms(nanos))
        position += 1
        history.append(token)
        pendingContext += 1
        trace(
            .aside, at: position - 1, rows: 1, accepted: 0, draftNanos: 0, stepNanos: nanos,
            draft: [])
        return pick
    }

    /// One plain decode step once the drafter's context is full. The rows
    /// still waiting go to the drafter first (they fit: the last draft did),
    /// so a later request can resume anywhere it covers; from here on the
    /// features stay with the target.
    private func stepPastTheDrafter(after token: Int32) async throws -> Int32 {
        if pendingContext > 0 {
            try drafter.appendContext(rows: pendingContext)
            pendingContext = 0
        }
        let started = Self.now()
        let pick = try await runner.decodeSpeculativeStep(token: token, position: position)
        let nanos = Self.now() - started
        stats.asideSteps += 1
        stats.asideNanos += nanos
        position += 1
        history.append(token)
        trace(
            .aside, at: position - 1, rows: 1, accepted: 0, draftNanos: 0, stepNanos: nanos,
            draft: [])
        return pick
    }

    /// A drafted step's tokens and time, against a plain step's time as the
    /// cost model has it now.
    private func recordForAside(tokens: Int, since start: UInt64) {
        let plainMs = online?.stepMs(rows: 1) ?? decodeMs
        aside.record(tokens: tokens, ms: Self.ms(Self.now() - start), decodeMs: plainMs)
    }

    /// How many drafts the target confirmed: drafts are kept while each
    /// equals the target's pick after the row before it.
    public static func acceptedDrafts(drafts: [Int32], picks: [Int32]) -> Int {
        var accepted = 0
        while accepted < drafts.count, accepted < picks.count,
            drafts[accepted] == picks[accepted]
        {
            accepted += 1
        }
        return accepted
    }

    static func now() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
    static func ms(_ nanos: UInt64) -> Double { Double(nanos) / 1e6 }
}
