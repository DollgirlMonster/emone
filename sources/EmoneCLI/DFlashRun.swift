import Emone
import Foundation

/// `EmoneCLI dflash-run`: real DFlash speculative decoding, timed against
/// plain greedy decode on the same prompts, and checked token for token.
///
/// Per prompt:
/// 1. Plain greedy decode (`runRawCompletion`, the server's loop): the tokens
///    speculative decoding must reproduce, and the tok/s it must beat.
/// 2. The speculative loop. The prompt is prefilled exactly as step 1 did,
///    capturing the drafter's target features; then each pass drafts a block
///    on the GPU, picks how many rows to verify (`--policy`), and either runs
///    one decode step (one row) or verifies the block on decode's arithmetic,
///    keeps the drafts that match the target's own picks plus the target's
///    next token, and rolls the rest back. The kept positions' features go to
///    the drafter's context before the next draft, in the same command buffer.
///
/// `match` says whether the speculative tokens equal the plain ones: the loop
/// is lossless only if they always do. Needs `EMONE_VERIFY_ROWS=1` (verify
/// on decode's kernels) and `EMONE_PREFILL_ANE=off`.
public enum DFlashRunCommand {
    public static let usage = """
        usage: EmoneCLI dflash-run --model <install> --drafter <dir> --prompts <file>
                 [--max-new 256] [--raw] [--thinking on|off] [--chunk <tokens>]
                 [--policy evict|block:<k>] [--cost 1:17,2:25,4:36,8:61,16:109]
                 [--decode-ms 17|auto] [--online-cost] [--max-rows 16]
                 [--step-aside on|off]
          --policy: evict (default) verifies the prefix with the most expected
          tokens per ms by the drafter's probabilities and --cost, one row being
          a plain decode step at --decode-ms; block:<k> always verifies k rows.
          --decode-ms auto: each prompt's own plain decode ms per token.
          --online-cost: evict learns its costs in the run: each pass is the
          drafter's mean time plus the rows' recent median verify and commit
          time (one row: a decode step), with --cost and --decode-ms as the
          prior.
          --max-rows: the most rows a pass verifies (2 ... 16).
          --step-aside (on by default): when the last 8 drafted passes cost more
          per token than a plain decode step, decode plainly for a while (16
          steps, doubling while drafting keeps losing, up to 512), then draft
          again. Needs a decode time (--decode-ms).
          Needs EMONE_VERIFY_ROWS=1 and EMONE_PREFILL_ANE=off. EMONE_DFLASH_SPLIT=1
          times the drafter phase by phase and the verify head apart from its
          picks; EMONE_DFLASH_HEAD=auto|rows|qmm16|qmm|exact and
          EMONE_DFLASH_SPLITK=0 pick the draft head and turn split-K off;
          EMONE_DFLASH_PICKS=sampler takes verify picks one sampler pass a row.
        """

    enum Policy: Equatable {
        case evict
        case block(Int)
    }

    struct Options: Equatable {
        var model = ""
        var drafter = ""
        var prompts = ""
        var maxNew = 256
        var raw = false
        var thinking = "off"
        var chunk: Int?
        var policy = Policy.evict
        var cost: VerifyCostTable?
        var decodeMs: Double?
        /// Each prompt's plain decode ms per token as `decodeMs`.
        var autoDecode = false
        var onlineCost = false
        var maxRows = 16
        var stepAside = true
    }

    static func parse(_ argv: [String]) -> Options? {
        var o = Options()
        var index = 0
        while index < argv.count {
            if argv[index] == "--raw" || argv[index] == "--online-cost" {
                if argv[index] == "--raw" { o.raw = true } else { o.onlineCost = true }
                index += 1
                continue
            }
            guard index + 1 < argv.count else { return nil }
            let value = argv[index + 1]
            switch argv[index] {
            case "--model": o.model = value
            case "--drafter": o.drafter = value
            case "--prompts": o.prompts = value
            case "--max-new":
                guard let v = Int(value), v > 0 else { return nil }; o.maxNew = v
            case "--thinking":
                guard ["on", "off"].contains(value) else { return nil }; o.thinking = value
            case "--chunk": guard let v = Int(value), v >= 32 else { return nil }; o.chunk = v
            case "--policy":
                if value == "evict" {
                    o.policy = .evict
                } else if value.hasPrefix("block:"), let k = Int(value.dropFirst(6)),
                    (2...16).contains(k)
                {
                    o.policy = .block(k)
                } else {
                    return nil
                }
            case "--cost":
                guard let table = VerifyCostTable(value) else { return nil }; o.cost = table
            case "--decode-ms":
                if value == "auto" {
                    o.autoDecode = true
                } else {
                    guard let v = Double(value), v > 0 else { return nil }; o.decodeMs = v
                }
            case "--max-rows":
                guard let v = Int(value), (2...16).contains(v) else { return nil }; o.maxRows = v
            case "--step-aside":
                guard ["on", "off"].contains(value) else { return nil }; o.stepAside = value == "on"
            default: return nil
            }
            index += 2
        }
        guard !o.model.isEmpty, !o.drafter.isEmpty, !o.prompts.isEmpty else { return nil }
        if o.policy == .evict, o.cost == nil || (o.decodeMs == nil && !o.autoDecode) {
            return nil
        }
        if case .block(let k) = o.policy, k > o.maxRows { o.maxRows = k }
        return o
    }

    public static func run(
        _ argv: [String], stdout: FileHandle = .standardOutput,
        stderr: FileHandle = .standardError
    ) async -> Int32 {
        guard let options = parse(argv) else {
            stderr.write(Data("\(usage)\n".utf8))
            return 2
        }
        do {
            return try await measure(options, say: { stdout.write(Data(($0 + "\n").utf8)) })
        } catch {
            stderr.write(Data("error: \(error)\n".utf8))
            return 1
        }
    }

    static func now() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
    static func ms(_ nanos: UInt64) -> Double { Double(nanos) / 1e6 }
    static func f2(_ value: Double) -> String { String(format: "%.2f", value) }

    /// Rows to verify for a draft whose top picks have probabilities `probs`,
    /// EVICT's costs being `online`'s when learning, else the table's with
    /// one row at `decodeMs`.
    static func verifyRows(
        for probs: [Float], options o: Options, decodeMs: Double, online: OnlineCost?
    ) -> Int {
        switch o.policy {
        case .block(let k): return k
        case .evict:
            if let online {
                return DFlashPolicy.evictRows(probs: probs, maxRows: o.maxRows) {
                    online.passMs(rows: $0)
                }
            }
            guard let cost = o.cost else { return 1 }
            return DFlashPolicy.evictRows(
                probs: probs, maxRows: o.maxRows, cost: cost, decodeMs: decodeMs)
        }
    }

    /// EVICT's costs learnt in the run (`--online-cost`). A pass of R rows
    /// costs the drafter's mean pass time plus R rows' verify and commit time;
    /// a one-row pass, the drafter plus a decode step. Each R's time is the
    /// median of its last `window` passes shrunk toward the prior (the
    /// `--cost` table, scaled by the median of recent passes' measured-to-table
    /// ratios, so rows never tried move with the rest; one row: `decodeMs`),
    /// the prior counting as `priorWeight` passes. The drafter's time counts
    /// because every pass pays it: a pass that keeps fewer tokens means more
    /// passes. Medians over a sliding window, and a pass counted at no more
    /// than `stallFactor` times its current estimate, keep a stall or a slow
    /// stretch (a pipeline compiled mid-run, another process busy) from
    /// skewing the table for the rest of the run, while a lasting change
    /// (longer context, a quieter machine) still moves it.
    struct OnlineCost {
        static let priorWeight = 4.0
        static let stallFactor = 2.0
        /// How many recent passes of each row count a median is taken over.
        static let window = 31
        /// Recent measured-to-table ratios the scale is the median of.
        static let ratioWindow = 63
        let table: VerifyCostTable
        var decodeMs: Double
        private var samples: [Int: [Double]] = [:]
        private var ratios: [Double] = []
        private var draftSum = 0.0
        private var draftCount = 0

        init(table: VerifyCostTable, decodeMs: Double) {
            self.table = table
            self.decodeMs = decodeMs
        }

        mutating func recordDraft(ms: Double) {
            draftSum += ms
            draftCount += 1
        }

        /// One pass of `rows` rows took `ms` after the draft (a decode step
        /// for one row).
        mutating func record(rows: Int, ms: Double) {
            let estimate = stepMs(rows: rows)
            let counted = estimate > 0 ? min(ms, Self.stallFactor * estimate) : ms
            var recent = samples[rows] ?? []
            recent.append(counted)
            if recent.count > Self.window { recent.removeFirst(recent.count - Self.window) }
            samples[rows] = recent
            let prior = table.ms(rows: rows)
            if rows > 1, prior > 0 {
                ratios.append(counted / prior)
                if ratios.count > Self.ratioWindow {
                    ratios.removeFirst(ratios.count - Self.ratioWindow)
                }
            }
        }

        /// The middle value (the mean of the two middle ones for an even
        /// count); nil when empty.
        static func median(_ values: [Double]) -> Double? {
            guard !values.isEmpty else { return nil }
            let sorted = values.sorted()
            let mid = sorted.count / 2
            return sorted.count % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
        }

        var draftMs: Double { draftCount == 0 ? 0 : draftSum / Double(draftCount) }
        /// Measured verify time over the table's: the median of the recent
        /// verify passes' ratios.
        var scale: Double { Self.median(ratios) ?? 1 }

        /// The time after the draft of a pass of `rows` rows.
        func stepMs(rows: Int) -> Double {
            let prior = rows == 1 ? decodeMs : table.ms(rows: rows) * scale
            guard let recent = samples[rows], let middle = Self.median(recent) else {
                return prior
            }
            let n = Double(recent.count)
            return (prior * Self.priorWeight + middle * n) / (Self.priorWeight + n)
        }

        func passMs(rows: Int) -> Double { draftMs + stepMs(rows: rows) }

        /// `draft=… 1:… 2:… 4:… 8:… 16:…` for the log.
        var summary: String {
            let rows = [1, 2, 3, 4, 6, 8, 12, 16]
            return "draft=\(DFlashRunCommand.f2(draftMs)) scale=\(DFlashRunCommand.f2(scale)) "
                + rows.map { "\($0):\(DFlashRunCommand.f2(stepMs(rows: $0)))" }
                .joined(separator: " ")
        }
    }

    /// FNV-1a over the tokens' little-endian bytes: a run's plain greedy
    /// output, printed per prompt so two runs (two builds, or a switch on and
    /// off) can be checked for the same tokens.
    static func tokenHash(_ tokens: [Int32]) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for token in tokens {
            var bits = UInt32(bitPattern: token)
            for _ in 0..<4 {
                hash = (hash ^ UInt64(bits & 0xFF)) &* 0x0000_0100_0000_01b3
                bits >>= 8
            }
        }
        return hash
    }

    /// The first index where `a` and `b` differ, counting a missing token as
    /// a difference; nil when they are the same.
    static func firstDifference(_ a: [Int32], _ b: [Int32]) -> Int? {
        for index in 0..<min(a.count, b.count) where a[index] != b[index] {
            return index
        }
        return a.count == b.count ? nil : min(a.count, b.count)
    }

    /// How many drafts the target confirmed: drafts are kept while each
    /// equals the target's pick after the row before it.
    static func acceptedDrafts(drafts: [Int32], picks: [Int32]) -> Int {
        var accepted = 0
        while accepted < drafts.count, accepted < picks.count, drafts[accepted] == picks[accepted] {
            accepted += 1
        }
        return accepted
    }

    /// Stepping aside: when the last `window` drafted passes cost more per
    /// token than a plain decode step (at long context the drafter and the
    /// verify cost more and drafts land less often), decode plainly for
    /// `pause` steps, then draft again. The window after a pause decides
    /// again: losing doubles the next pause, up to `maxPause`, so a stretch
    /// where drafting never pays costs one window of passes per pause; a
    /// full window that wins puts the pause back to `firstPause`. A plain
    /// step is decode's own, so the tokens are the same either way.
    struct StepAside {
        static let window = 8
        static let firstPause = 16
        static let maxPause = 512
        /// The next pause's length.
        private(set) var pause = firstPause
        /// Plain steps still to take before drafting again.
        private(set) var remaining = 0
        private var tokens: [Int] = []
        private var millis: [Double] = []

        /// One drafted pass: `count` tokens committed in `ms`, against a
        /// plain step's `decodeMs` (0: unknown, so never step aside).
        mutating func record(tokens count: Int, ms: Double, decodeMs: Double) {
            tokens.append(count)
            millis.append(ms)
            if tokens.count > Self.window {
                tokens.removeFirst()
                millis.removeFirst()
            }
            guard decodeMs > 0, tokens.count == Self.window else { return }
            let perToken = millis.reduce(0, +) / Double(max(1, tokens.reduce(0, +)))
            if perToken > decodeMs {
                remaining = pause
                pause = min(pause * 2, Self.maxPause)
                tokens.removeAll()
                millis.removeAll()
            } else {
                pause = Self.firstPause
            }
        }

        /// Whether the next step is a plain one, counting it if so.
        mutating func takeStep() -> Bool {
            guard remaining > 0 else { return false }
            remaining -= 1
            return true
        }
    }

    struct Tally {
        var plainTokens = 0
        var plainNanos: UInt64 = 0
        var specTokens = 0
        var specNanos: UInt64 = 0
        var passes = 0
        var verifyPasses = 0
        var rows = 0
        var draftNanos: UInt64 = 0
        var verifyNanos: UInt64 = 0
        var commitNanos: UInt64 = 0
        var decodeNanos: UInt64 = 0
        var mismatches = 0
        /// Verify blocks refused because they could not run exactly.
        var inexactFallbacks = 0
        /// Plain decode steps taken while stepping aside (not passes).
        var asideSteps = 0
        var asideNanos: UInt64 = 0

        mutating func merge(_ o: Tally) {
            plainTokens += o.plainTokens
            plainNanos += o.plainNanos
            specTokens += o.specTokens
            specNanos += o.specNanos
            passes += o.passes
            verifyPasses += o.verifyPasses
            rows += o.rows
            draftNanos += o.draftNanos
            verifyNanos += o.verifyNanos
            commitNanos += o.commitNanos
            decodeNanos += o.decodeNanos
            mismatches += o.mismatches
            inexactFallbacks += o.inexactFallbacks
            asideSteps += o.asideSteps
            asideNanos += o.asideNanos
        }

        var line: String {
            let plainRate = Double(plainTokens) / max(1e-9, Double(plainNanos) / 1e9)
            let specRate = Double(specTokens) / max(1e-9, Double(specNanos) / 1e9)
            let f2 = DFlashRunCommand.f2
            let ms = DFlashRunCommand.ms
            let p = Double(max(1, passes))
            return "plain_tok_s=\(f2(plainRate))\tspec_tok_s=\(f2(specRate))"
                + "\tspeedup=\(f2(specRate / max(1e-9, plainRate)))"
                + "\tpasses=\(passes)\ttau=\(f2(Double(specTokens - asideSteps) / p))"
                + "\tmean_rows=\(f2(Double(rows) / p))"
                + "\tdecode_steps=\(passes - verifyPasses)"
                + "\tms_per_pass draft=\(f2(ms(draftNanos) / p))"
                + " verify=\(f2(ms(verifyNanos) / Double(max(1, verifyPasses))))"
                + " commit=\(f2(ms(commitNanos) / Double(max(1, verifyPasses))))"
                + " decode=\(f2(ms(decodeNanos) / Double(max(1, passes - verifyPasses))))"
                + "\taside_steps=\(asideSteps)"
                + " aside_ms=\(f2(ms(asideNanos) / Double(max(1, asideSteps))))"
                + "\tinexact_fallbacks=\(inexactFallbacks)\tmismatched_prompts=\(mismatches)"
        }
    }

    static func measure(_ o: Options, say: (String) -> Void) async throws -> Int32 {
        let drafterURL = URL(fileURLWithPath: o.drafter)
        let drafterConfig = try DFlashDrafterConfig.read(
            drafterURL.appendingPathComponent("config.json"))
        let accept = DFlashAcceptCommand.Options(
            model: o.model, drafter: o.drafter, prompts: o.prompts, maxNew: o.maxNew,
            raw: o.raw, thinking: o.thinking, chunk: o.chunk)
        let maxContext = 16_384
        let loaded = try await DFlashAcceptCommand.load(accept, maxContext: maxContext)
        let session = try loaded.runner.makeSpeculativeBlockSession(
            maxRows: o.maxRows, featureLayers: drafterConfig.targetLayerIDs,
            featureRowCapacity: loaded.prefill.chunkTokens, samplingVocab: loaded.samplingVocab,
            logitSoftcap: loaded.softcap)
        let drafter = try DFlashDrafter(
            directory: drafterURL, runner: loaded.runner, session: session,
            maxContext: maxContext, samplingVocab: loaded.samplingVocab)
        let c = drafter.config
        let decodeSetting = o.autoDecode ? "auto" : (o.decodeMs.map { f2($0) } ?? "-")
        var header = "# drafter: \(c.layers) layers, hidden \(c.hidden), block \(c.blockSize), "
        header += "target layers \(c.targetLayerIDs); policy \(o.policy), max rows \(o.maxRows); "
        header += "head \(session.draftHeadMode.rawValue), split-K \(drafter.splitK), "
        header += "verify picks \(session.verifyPicksMode.rawValue), "
        header += "split timing \(DFlashDrafter.splitTiming), online cost \(o.onlineCost), "
        header += "decode-ms \(decodeSetting)"
        say(header)
        // A verify block is decode's arithmetic only on the resident expert
        // path, so every routed expert is read in before anything is timed
        // (and plain decode then runs warm too).
        let warmStarted = now()
        let warmedBefore = loaded.runner.totalResidentWarmedExperts
        await loaded.runner.warmResidentExpertsWhileIdle()
        let ready = try await loaded.runner.speculativeVerifyReady(rows: 2)
        say(
            "# warm: \(loaded.runner.totalResidentWarmedExperts &- warmedBefore) experts read in "
                + "\(f2(ms(now() - warmStarted) / 1000)) s; every expert resident: \(ready)")
        guard ready else { throw DFlashRunError.notResident }
        let text = try String(contentsOfFile: o.prompts, encoding: .utf8)
        let prompts = DFlashAcceptCommand.splitPrompts(text)
        guard !prompts.isEmpty else { throw DFlashRunError.noPrompts }
        say("prompt\tP\tN\t" + "result")
        var total = Tally()
        var online: OnlineCost?
        if o.onlineCost, o.policy == .evict, let table = o.cost {
            online = OnlineCost(table: table, decodeMs: o.decodeMs ?? 0)
        }
        for (index, prompt) in prompts.enumerated() {
            let ids: [Int32]
            if o.raw {
                ids = loaded.tokenizer.encode(prompt, addBOS: true)
            } else {
                let rendered = try loaded.tokenizer.applyChatTemplate([
                    GFTokenizer.Message(role: .user, content: prompt)
                ])
                ids = loaded.tokenizer.encode(rendered, addBOS: false)
            }
            guard ids.count + o.maxNew + c.blockSize + 1 < maxContext else {
                say("# prompt \(index) skipped: \(ids.count) tokens is too long")
                continue
            }
            let (tally, firstMismatch, n, plainHash) = try await runPrompt(
                ids, options: o, loaded: loaded, drafter: drafter, online: &online)
            total.merge(tally)
            let match = firstMismatch.map { "differ_at=\($0)" } ?? "identical"
            let hash = String(plainHash, radix: 16)
            say("\(index)\t\(ids.count)\t\(n)\t\(tally.line)\t\(match)\tplain_fnv=\(hash)")
        }
        say("SUMMARY\t" + total.line)
        if let online { say("# online cost (ms after the draft by rows): \(online.summary)") }
        let headPasses = session.verifyHeadPasses
        let headMs = session.verifyHeadMillis / Double(max(1, headPasses))
        say("# verify head + picks: \(f2(headMs)) GPU ms per pass over \(headPasses) passes")
        if DFlashDrafter.splitTiming {
            let passes = Double(max(1, headPasses))
            let gemv = f2(session.verifyGemvMillis / passes)
            let picks = f2(session.verifyPicksMillis / passes)
            say("VERIFY_HEAD\tgemv=\(gemv)\tpicks=\(picks)")
        }
        if DFlashDrafter.splitTiming {
            let passes = Double(max(1, drafter.timedPasses))
            let parts = DFlashDrafter.phases.map { name in
                "\(name)=\(f2((drafter.phaseMillis[name] ?? 0) / passes))"
            }
            let sum = drafter.phaseMillis.values.reduce(0, +) / passes
            say(
                "DRAFT_PHASES\tpasses=\(drafter.timedPasses)\tgpu_ms_per_pass=\(f2(sum))\t"
                    + parts.joined(separator: "\t"))
        }
        return total.mismatches == 0 ? 0 : 3
    }

    enum DFlashRunError: Error, CustomStringConvertible {
        case noPrompts
        case notResident
        var description: String {
            switch self {
            case .noPrompts: "no prompts"
            case .notResident:
                "the routed experts are not all resident after the warm (is the expert cache "
                    + "smaller than the model, or EMONE_DECODE_RESIDENT=0?), so no verify "
                    + "block could run on decode's arithmetic"
            }
        }
    }

    /// One prompt's two runs, plain greedy decode then speculative: the
    /// tally, where (if anywhere) the speculative tokens first differ, the
    /// plain token count and the plain tokens' `tokenHash`.
    /// Plain greedy decode of `ids` on the server's completion path: the
    /// tokens, and the decode seconds after the first.
    static func plainGreedy(
        _ ids: [Int32], options o: Options, loaded: DFlashAcceptCommand.Loaded
    ) async throws -> ([Int32], Double) {
        await loaded.runner.resetSequence(slot: 0)
        let scratch = try RawCompletionScratch(
            context: loaded.context, vocab: loaded.vocab, samplingVocab: loaded.samplingVocab,
            logitSoftcap: loaded.softcap)
        let config = GenerationConfig(
            maxNewTokens: o.maxNew, temperature: 0, topK: nil, topP: nil, presencePenalty: 0,
            minP: 0, repetitionPenalty: 1, seed: 0)
        var plain: [Int32] = []
        let result = try await runRawCompletion(
            producer: loaded.runner, tokenizer: loaded.tokenizer, promptIds: ids, config: config,
            context: loaded.context, scratch: scratch, prefillConfig: loaded.prefill
        ) { progress in
            if case .token(_, let id, _) = progress { plain.append(id) }
        }
        return (plain, result.decodeSeconds)
    }

    /// One plain decode step taken while stepping aside, after `token` at
    /// `position`. Its features wait in row `pendingContext` for the next
    /// draft; the rows go to the drafter early only if they fill.
    static func asideStep(
        token: Int32, position: Int, runner: RealForwardRunner, drafter: DFlashDrafter,
        pendingContext: inout Int, tally: inout Tally, online: inout OnlineCost?
    ) async throws -> Int32 {
        if pendingContext == drafter.contextRowCapacity {
            try drafter.appendContext(rows: pendingContext)
            pendingContext = 0
        }
        let started = now()
        let pick = try await runner.decodeSpeculativeStep(
            token: token, position: position, featureRow: pendingContext)
        let nanos = now() - started
        tally.asideSteps += 1
        tally.asideNanos += nanos
        online?.record(rows: 1, ms: ms(nanos))
        pendingContext += 1
        return pick
    }

    static func runPrompt(
        _ ids: [Int32], options o: Options, loaded: DFlashAcceptCommand.Loaded,
        drafter: DFlashDrafter, online: inout OnlineCost?
    ) async throws -> (Tally, Int?, Int, UInt64) {
        let runner = loaded.runner
        var tally = Tally()

        // 1. Plain greedy decode.
        let (plain, plainSeconds) = try await plainGreedy(ids, options: o, loaded: loaded)
        tally.plainTokens = plain.count
        tally.plainNanos = UInt64(plainSeconds * 1e9)
        var decodeMs = o.decodeMs ?? 0
        if o.autoDecode, !plain.isEmpty {
            decodeMs = plainSeconds * 1000 / Double(plain.count)
            online?.decodeMs = decodeMs
        }

        // 2. Speculative.
        await runner.resetSequence(slot: 0)
        drafter.reset()
        let stops = loaded.tokenizer.stopTokenIDs
        var next = try await runner.prefillCapturingFeatures(
            tokens: ids[...], startPosition: 0, config: loaded.prefill
        ) { rows in try drafter.appendContext(rows: rows) }
        let started = now()
        var out: [Int32] = []
        var stopped = false
        func emit(_ token: Int32) {
            guard !stopped else { return }
            if stops.contains(token) {
                stopped = true
                return
            }
            out.append(token)
            if out.count >= o.maxNew { stopped = true }
        }
        emit(next)
        var position = ids.count
        var pendingContext = 0
        let headRows: Int
        switch o.policy {
        case .block(let k): headRows = k - 1
        case .evict: headRows = o.maxRows - 1
        }
        var aside = StepAside()
        while !stopped {
            if o.stepAside, aside.takeStep() {
                next = try await asideStep(
                    token: next, position: position, runner: runner, drafter: drafter,
                    pendingContext: &pendingContext, tally: &tally, online: &online)
                position += 1
                emit(next)
                continue
            }
            tally.passes += 1
            // A prompt's first pass carries one-time costs; it doesn't count.
            let counts = tally.passes > 1
            // Draft, after handing the drafter the positions the last pass kept.
            let t0 = now()
            let top = try drafter.appendAndDraft(
                contextRows: pendingContext, lastToken: next, headRows: headRows)
            let draftNanos = now() - t0
            tally.draftNanos += draftNanos
            online?.recordDraft(ms: ms(draftNanos))
            // Never verify more rows than tokens still wanted.
            let chosen = verifyRows(
                for: top.map { $0.prob }, options: o, decodeMs: decodeMs, online: online)
            let rows = min(chosen, o.maxNew - out.count)
            tally.rows += rows
            let drafts = top.prefix(rows - 1).map { $0.id }
            let t1 = now()
            var verified: [Int32]?
            if rows > 1 {
                verified = try await runner.verifySpeculativeBlock(
                    tokens: [next] + drafts, startPosition: position, config: loaded.prefill)
                if verified == nil { tally.inexactFallbacks += 1 }
            }
            guard let picks = verified else {
                // One row, or a block that could not run exactly: a plain
                // decode step, which is decode's by definition.
                let stepStarted = now()
                let pick = try await runner.decodeSpeculativeStep(token: next, position: position)
                let stepNanos = now() - stepStarted
                tally.decodeNanos += stepNanos
                online?.record(rows: 1, ms: ms(stepNanos))
                if counts {
                    // Against a plain step's time as the cost model has it now.
                    let plainMs = online?.stepMs(rows: 1) ?? decodeMs
                    aside.record(tokens: 1, ms: ms(now() - t0), decodeMs: plainMs)
                }
                position += 1
                pendingContext = 1
                next = pick
                emit(pick)
                continue
            }
            tally.verifyPasses += 1
            let t2 = now()
            let accepted = acceptedDrafts(drafts: drafts, picks: picks)
            try await runner.commitSpeculativeBlock(
                keepRows: accepted + 1, passRows: rows, startPosition: position)
            tally.verifyNanos += t2 - t1
            tally.commitNanos += now() - t2
            online?.record(rows: rows, ms: ms(now() - t1))
            if counts {
                let plainMs = online?.stepMs(rows: 1) ?? decodeMs
                aside.record(tokens: accepted + 1, ms: ms(now() - t0), decodeMs: plainMs)
            }
            position += accepted + 1
            pendingContext = accepted + 1
            next = picks[accepted]
            for token in drafts.prefix(accepted) { emit(token) }
            emit(next)
        }
        tally.specNanos = now() - started
        tally.specTokens = out.count
        let firstMismatch = firstDifference(out, plain)
        if firstMismatch != nil { tally.mismatches = 1 }
        return (tally, firstMismatch, plain.count, tokenHash(plain))
    }
}
