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
                 [--step-aside on|off] [--plain-start 4] [--trace <file>] [--oracle]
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
          per token than a plain decode step, or 3 or more already cost two plain
          steps more than plain decode, decode plainly for a while (16 steps,
          doubling while drafting keeps losing, up to 512), then draft again,
          3 passes deciding. EMONE_DFLASH_ASIDE=classic: only a full window of
          8 decides. Needs a decode time (--decode-ms).
          --plain-start: plain decode steps each reply starts with before its
          first draft (0: draft from the first step).
          --trace: one JSON line per step to <file>: its kind, position, rows,
          drafts kept, draft and step ms, the drafter's probability of each
          draft, and the target's probability of each pick it kept (read back
          on the host, so traced runs are a little slower); and one line per
          prompt with its plain decode ms per token.
          --oracle: every step a full pass of --max-rows rows that keeps one
          token, so a trace says how many drafts a pass would keep at every
          position. Slow; the tokens must still match plain decode's.
          Needs EMONE_VERIFY_ROWS=1 and EMONE_PREFILL_ANE=off. EMONE_DFLASH_SPLIT=1
          times the drafter phase by phase and the verify head apart from its
          picks; EMONE_DFLASH_HEAD=auto|rows|qmm16|qmm|exact and
          EMONE_DFLASH_SPLITK=0 pick the draft head and turn split-K off;
          EMONE_DFLASH_HEAD_VOCAB=<ids> drafts over ids below it only;
          EMONE_DFLASH_WEIGHTS=q4 runs the drafter's block on 4-bit weights;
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
        var plainStart = DFlashSpeculativeDecoder.Settings().plainStart
        var trace: String?
        var oracle = false
    }

    static func parse(_ argv: [String]) -> Options? {
        var o = Options()
        var index = 0
        while index < argv.count {
            let flag = argv[index]
            if ["--raw", "--online-cost", "--oracle"].contains(flag) {
                if flag == "--raw" { o.raw = true }
                if flag == "--online-cost" { o.onlineCost = true }
                if flag == "--oracle" { o.oracle = true }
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
            case "--plain-start":
                guard let v = Int(value), v >= 0 else { return nil }; o.plainStart = v
            case "--trace": o.trace = value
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
    static func f3(_ value: Double) -> String { String(format: "%.3f", value) }

    /// `--trace`'s file, made empty.
    static func openTrace(_ path: String) throws -> FileHandle {
        guard FileManager.default.createFile(atPath: path, contents: nil) else {
            throw DFlashRunError.trace(path)
        }
        return try FileHandle(forWritingTo: URL(fileURLWithPath: path))
    }

    /// One step of prompt `prompt` as a JSON line (no newline).
    static func traceLine(prompt: Int, _ t: DFlashSpeculativeDecoder.Trace) -> String {
        func list(_ values: [Float]) -> String {
            "[" + values.map { String(format: "%.4f", $0) }.joined(separator: ",") + "]"
        }
        var line = "{\"prompt\":\(prompt),\"kind\":\"\(t.kind.rawValue)\""
        line += ",\"pos\":\(t.position),\"rows\":\(t.rows),\"acc\":\(t.accepted)"
        line += ",\"draft_ms\":\(f3(t.draftMs)),\"step_ms\":\(f3(t.stepMs))"
        line += ",\"q\":\(list(t.draftProbs)),\"p\":\(list(t.targetProbs))}"
        return line
    }

    /// EVICT's costs learnt in the run (`--online-cost`), and stepping aside
    /// (`--step-aside`): the loop's own types, in the Emone module.
    typealias OnlineCost = DFlashOnlineCost
    typealias StepAside = DFlashStepAside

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
        DFlashSpeculativeDecoder.acceptedDrafts(drafts: drafts, picks: picks)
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
        /// The prompt's prefill: plain, and the decoder's `prepare` with
        /// where its time went.
        var plainPrefillNanos: UInt64 = 0
        var specPrefillNanos: UInt64 = 0
        var prepare = DFlashSpeculativeDecoder.Stats()

        /// A prompt's speculative steps, from the decoder's counts.
        mutating func add(_ d: DFlashSpeculativeDecoder.Stats) {
            passes += d.passes
            verifyPasses += d.verifyPasses
            rows += d.rows
            draftNanos += d.draftNanos
            verifyNanos += d.verifyNanos
            commitNanos += d.commitNanos
            decodeNanos += d.decodeNanos
            asideSteps += d.asideSteps
            asideNanos += d.asideNanos
            inexactFallbacks += d.inexactFallbacks
        }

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
            plainPrefillNanos += o.plainPrefillNanos
            specPrefillNanos += o.specPrefillNanos
            prepare.prepareSetupNanos += o.prepare.prepareSetupNanos
            prepare.prepareSpanNanos += o.prepare.prepareSpanNanos
            prepare.prepareContextNanos += o.prepare.prepareContextNanos
            prepare.preparePickNanos += o.prepare.preparePickNanos
        }

        var line: String {
            let plainRate = Double(plainTokens) / max(1e-9, Double(plainNanos) / 1e9)
            let specRate = Double(specTokens) / max(1e-9, Double(specNanos) / 1e9)
            let f2 = DFlashRunCommand.f2
            let ms = DFlashRunCommand.ms
            let p = Double(max(1, passes))
            let steps =
                "plain_tok_s=\(f2(plainRate))\tspec_tok_s=\(f2(specRate))"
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
            let prefill =
                "\tprefill_ms plain=\(f2(ms(plainPrefillNanos)))"
                + " spec=\(f2(ms(specPrefillNanos)))"
                + " (setup=\(f2(ms(prepare.prepareSetupNanos)))"
                + " spans=\(f2(ms(prepare.prepareSpanNanos)))"
                + " context=\(f2(ms(prepare.prepareContextNanos)))"
                + " pick=\(f2(ms(prepare.preparePickNanos))))"
            return steps + prefill
        }
    }

    /// The run's first line: the drafter and every setting that moves time.
    static func header(
        _ o: Options, drafter: DFlashDrafter, session: SpeculativeBlockSession
    ) -> String {
        let c = drafter.config
        let decodeSetting = o.autoDecode ? "auto" : (o.decodeMs.map { f2($0) } ?? "-")
        var header = "# drafter: \(c.layers) layers, hidden \(c.hidden), block \(c.blockSize), "
        header += "target layers \(c.targetLayerIDs); policy \(o.policy), max rows \(o.maxRows); "
        header += "head \(session.draftHeadMode.rawValue) over \(drafter.headVocab) ids, "
        header += "split-K \(drafter.splitK), concurrent \(drafter.concurrent), "
        header += "skinny \(drafter.skinnyKernel.rawValue), commit layers \(drafter.commitLayers), "
        header += "weights \(drafter.weightFormat.rawValue) "
        header += "(\(drafter.quantizedProjections) projections 4-bit), "
        header += "verify picks \(session.verifyPicksMode.rawValue), "
        header += "split timing \(DFlashDrafter.splitTiming), online cost \(o.onlineCost), "
        header += "decode-ms \(decodeSetting), "
        header += "step aside \(o.stepAside ? DFlashStepAside.Rule.configured.rawValue : "off"), "
        header += "plain start \(o.plainStart), "
        header += "verify \(RealForwardRunner.verifyKernelSettings)"
        if o.oracle { header += ", ORACLE (one token per full pass)" }
        if let trace = o.trace { header += ", trace \(trace)" }
        return header
    }

    /// One `VERIFY_ROWS` line: a row count's passes and mean wall ms, and
    /// under EMONE_KERNEL_STATS the mean GPU busy ms and each role's mean
    /// GPU ms (`prefill_split_` dropped from stage names).
    static func verifyRowsLine(
        rows: Int, _ entry: SpeculativeBlockSession.VerifyRowsProfile
    ) -> String {
        let n = Double(max(1, entry.passes))
        var line = "VERIFY_ROWS\trows=\(rows)\tpasses=\(entry.passes)"
        line += "\twall_ms=\(f2(entry.wallMillis / n))"
        guard !entry.roleMillis.isEmpty else { return line }
        line += "\tbusy_ms=\(f2(entry.busyMillis / n))"
        for (role, millis) in entry.roleMillis.sorted(by: { $0.key < $1.key }) {
            let name = role.hasPrefix("prefill_split_") ? String(role.dropFirst(14)) : role
            line += "\t\(name)=\(f3(millis / n))"
        }
        return line
    }

    /// The lines after the summary: the costs learnt, and the verify head's,
    /// each row count's verify passes and (under split timing) the drafter's GPU time.
    static func report(
        decoder: DFlashSpeculativeDecoder, drafter: DFlashDrafter,
        session: SpeculativeBlockSession, say: (String) -> Void
    ) {
        if let online = decoder.online {
            say("# online cost (ms after the draft by rows): \(online.summary)")
        }
        if drafter.gpuTimedPasses > 0 {
            let gpu = drafter.passGPUMillis / Double(drafter.gpuTimedPasses)
            let encode = drafter.passEncodeMillis / Double(drafter.gpuTimedPasses)
            say(
                "# drafter: \(f2(gpu)) GPU ms per pass over \(drafter.gpuTimedPasses) passes, "
                    + "\(f2(encode)) ms encoding")
        }
        let headPasses = session.verifyHeadPasses
        let headMs = session.verifyHeadMillis / Double(max(1, headPasses))
        say("# verify head + picks: \(f2(headMs)) GPU ms per pass over \(headPasses) passes")
        for (rows, entry) in session.verifyByRows.sorted(by: { $0.key < $1.key }) {
            say(verifyRowsLine(rows: rows, entry))
        }
        guard DFlashDrafter.splitTiming else { return }
        let verifyPasses = Double(max(1, headPasses))
        let gemv = f2(session.verifyGemvMillis / verifyPasses)
        let picks = f2(session.verifyPicksMillis / verifyPasses)
        say("VERIFY_HEAD\tgemv=\(gemv)\tpicks=\(picks)")
        let passes = Double(max(1, drafter.timedPasses))
        let parts = DFlashDrafter.phases.map { name in
            "\(name)=\(f2((drafter.phaseMillis[name] ?? 0) / passes))"
        }
        let sum = drafter.phaseMillis.values.reduce(0, +) / passes
        say(
            "DRAFT_PHASES\tpasses=\(drafter.timedPasses)\tgpu_ms_per_pass=\(f2(sum))\t"
                + parts.joined(separator: "\t"))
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
        say(header(o, drafter: drafter, session: session))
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
        var settings = DFlashSpeculativeDecoder.Settings()
        switch o.policy {
        case .evict: settings.policy = .evict
        case .block(let k): settings.policy = .block(k)
        }
        settings.maxRows = o.maxRows
        settings.stepAside = o.stepAside
        settings.plainStart = o.plainStart
        settings.oracle = o.oracle
        let decoder = DFlashSpeculativeDecoder(
            runner: loaded.runner, drafter: drafter, prefill: loaded.prefill,
            settings: settings, table: o.cost, decodeMs: o.decodeMs ?? 0,
            learnCosts: o.onlineCost)
        let traceFile = try o.trace.map(openTrace)
        defer { try? traceFile?.close() }
        for (index, prompt) in prompts.enumerated() {
            if let traceFile {
                decoder.onTrace = {
                    let line = DFlashRunCommand.traceLine(prompt: index, $0)
                    traceFile.write(Data((line + "\n").utf8))
                }
            }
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
            let (tally, firstMismatch, plain) = try await runPrompt(
                ids, options: o, loaded: loaded, decoder: decoder)
            total.merge(tally)
            if let traceFile {
                let decodeMs = ms(tally.plainNanos) / Double(max(1, tally.plainTokens))
                var line = "{\"prompt\":\(index),\"kind\":\"plain\",\"P\":\(ids.count)"
                line += ",\"N\":\(plain.count),\"decode_ms\":\(f3(decodeMs))"
                line += ",\"identical\":\(firstMismatch == nil)}\n"
                traceFile.write(Data(line.utf8))
            }
            let match = firstMismatch.map { "differ_at=\($0)" } ?? "identical"
            let hash = String(tokenHash(plain), radix: 16)
            say(
                "\(index)\t\(ids.count)\t\(plain.count)\t\(tally.line)\t\(match)"
                    + "\tplain_fnv=\(hash)\t\(idsPast(plain))")
        }
        say("SUMMARY\t" + total.line)
        report(decoder: decoder, drafter: drafter, session: session, say: say)
        // Under EMONE_KERNEL_STATS the verify passes' buffers went to their
        // VERIFY_ROWS lines; what is left is the prompts' prefill and the
        // plain and aside decode steps.
        for role in loaded.runner.kernelGPUTimingSummary() {
            say("OTHER_ROLE\t\(role.role)\tms=\(f2(role.millis))\tcount=\(role.count)")
        }
        return total.mismatches == 0 ? 0 : 3
    }

    enum DFlashRunError: Error, CustomStringConvertible {
        case noPrompts
        case notResident
        case trace(String)
        var description: String {
            switch self {
            case .noPrompts: "no prompts"
            case .trace(let path): "cannot write the trace to \(path)"
            case .notResident:
                "the routed experts are not all resident after the warm (is the expert cache "
                    + "smaller than the model, or EMONE_DECODE_RESIDENT=0?), so no verify "
                    + "block could run on decode's arithmetic"
            }
        }
    }

    /// Plain greedy decode of `ids` on the server's completion path: the
    /// tokens, and the decode seconds after the first.
    static func plainGreedy(
        _ ids: [Int32], options o: Options, loaded: DFlashAcceptCommand.Loaded
    ) async throws -> (tokens: [Int32], decodeSeconds: Double, prefillSeconds: Double) {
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
        return (plain, result.decodeSeconds, result.prefillSeconds)
    }

    /// How many of `tokens` lie past each draft head width worth trying
    /// (`EMONE_DFLASH_HEAD_VOCAB`): drafts a head that narrow can never make.
    static func idsPast(_ tokens: [Int32]) -> String {
        [32_768, 65_536, 131_072].map { width in
            "past\(width / 1024)k=\(tokens.filter { Int($0) >= width }.count)"
        }.joined(separator: " ")
    }

    /// One prompt's two runs, plain greedy decode then speculative: the
    /// tally, where (if anywhere) the speculative tokens first differ, and
    /// the plain tokens.
    static func runPrompt(
        _ ids: [Int32], options o: Options, loaded: DFlashAcceptCommand.Loaded,
        decoder: DFlashSpeculativeDecoder
    ) async throws -> (Tally, Int?, [Int32]) {
        var tally = Tally()

        // 1. Plain greedy decode.
        let (plain, plainSeconds, plainPrefill) = try await plainGreedy(
            ids, options: o, loaded: loaded)
        tally.plainPrefillNanos = UInt64(plainPrefill * 1e9)
        tally.plainTokens = plain.count
        tally.plainNanos = UInt64(plainSeconds * 1e9)
        if o.autoDecode, !plain.isEmpty {
            decoder.decodeMs = plainSeconds * 1000 / Double(plain.count)
        }

        // 2. Speculative.
        let stops = loaded.tokenizer.stopTokenIDs
        let preparing = now()
        let beforePrepare = decoder.stats
        var next = try await decoder.prepare(promptIds: ids)
        tally.specPrefillNanos = now() - preparing
        tally.prepare = decoder.stats.since(beforePrepare)
        let before = decoder.stats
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
        while !stopped {
            let step = try await decoder.advance(boundaryToken: next, limit: o.maxNew - out.count)
            for token in step.tokenIDs { emit(token) }
            guard let last = step.tokenIDs.last else { break }
            next = last
        }
        tally.specNanos = now() - started
        tally.specTokens = out.count
        tally.add(decoder.stats.since(before))
        let firstMismatch = firstDifference(out, plain)
        if firstMismatch != nil { tally.mismatches = 1 }
        return (tally, firstMismatch, plain)
    }
}
