import Foundation
import Metal
import Emone

/// `EmoneCLI dflash-accept`: how many tokens per verify pass a DFlash block
/// drafter would get accepted on this model, measured offline, before any of
/// the speculative loop is built.
///
/// Per prompt:
/// 1. Greedy-decode `--max-new` tokens with the ordinary path. That sequence
///    is what greedy speculative decoding must reproduce token for token, so
///    it is the ground truth a draft is checked against.
/// 2. Re-prefill prompt + continuation with a decision readout capturing the
///    residual after the drafter's target layers at every position (the
///    features a verify pass would hand the drafter), plus the final-normed
///    rows, whose head argmax against the decoded tokens says how far the
///    prefill path agrees with decode (`agree`).
/// 3. Step DFlash exactly as `dflash_generate` does at temperature 0: context
///    is the features of every committed position; a block is the last
///    committed token plus masks; the drafted tokens are accepted while they
///    match the truth; a pass commits the accepted tokens plus the bonus one.
///
/// The drafter runs on the CPU in fp32 (`DFlashDrafterCPU`), with the
/// target's own embedding and LM head on the GPU. Its timings mean nothing;
/// `tau` (tokens committed per verify pass) is the result.
public enum DFlashAcceptCommand {
    public static let usage = """
        usage: EmoneCLI dflash-accept --model <install> --drafter <dir> --prompts <file>
                 [--max-new 256] [--raw] [--thinking on|off] [--chunk <tokens>]
                 [--verify-rows 4,8,16] [--policies block:8,trunc:6,evict]
                 [--cost 1:15,4:30,16:98 --decode-ms 15 [--draft-ms 3]]
          --verify-rows: block sizes to walk (each a verify pass of that many rows,
          drafting rows-1 tokens, as the reference's block_size); the same as
          block:<k> in --policies. Default: the drafter's own block.
          --policies: block:<k>, trunc:<k> (draft the full block, verify the first
          k-1 drafts), evict (verify the prefix with the most expected tokens per
          ms, from the drafter's probabilities and --cost; needs --cost and
          --decode-ms).
          --cost: measured verify ms by rows; with --decode-ms each walk also
          reports ms per token and the speedup over plain decode.
          --prompts: prompts separated by lines of exactly `---`; each is wrapped
          in the chat template as one user message unless --raw.
          Needs EMONE_PREFILL_ANE=off (the readout cannot follow ANE prefill).
        """

    struct Options: Equatable {
        var model = ""
        var drafter = ""
        var prompts = ""
        var maxNew = 256
        var raw = false
        var thinking = "off"
        var chunk: Int?
        var policies: [DFlashPolicy] = []
        var cost: VerifyCostTable?
        var decodeMs: Double?
        var draftMs = 0.0
    }

    static func parse(_ argv: [String]) -> Options? {
        var options = Options()
        var index = 0
        while index < argv.count {
            if argv[index] == "--raw" {
                options.raw = true
                index += 1
                continue
            }
            guard index + 1 < argv.count else { return nil }
            let value = argv[index + 1]
            switch argv[index] {
            case "--model": options.model = value
            case "--drafter": options.drafter = value
            case "--prompts": options.prompts = value
            case "--max-new":
                guard let v = Int(value), v > 16 else { return nil }; options.maxNew = v
            case "--thinking":
                guard ["on", "off"].contains(value) else { return nil }; options.thinking = value
            case "--chunk": guard let v = Int(value), v >= 32 else { return nil }; options.chunk = v
            case "--verify-rows":
                let rows = value.split(separator: ",").compactMap { Int($0) }
                guard !rows.isEmpty, rows.allSatisfy({ (2...64).contains($0) }) else {
                    return nil
                }
                options.policies += rows.map { .block($0) }
            case "--policies":
                guard let list = DFlashPolicy.parseList(value) else { return nil }
                options.policies += list
            case "--cost":
                guard let table = VerifyCostTable(value) else { return nil }
                options.cost = table
            case "--decode-ms":
                guard let v = Double(value), v > 0 else { return nil }; options.decodeMs = v
            case "--draft-ms":
                guard let v = Double(value), v >= 0 else { return nil }; options.draftMs = v
            default: return nil
            }
            index += 2
        }
        guard !options.model.isEmpty, !options.drafter.isEmpty, !options.prompts.isEmpty
        else { return nil }
        // EVICT chooses by cost, and a cost table means nothing without the
        // decode step it is compared with.
        if options.policies.contains(.evict), options.cost == nil || options.decodeMs == nil {
            return nil
        }
        if (options.cost == nil) != (options.decodeMs == nil) { return nil }
        return options
    }

    /// Prompts split on lines that are exactly `---`, blank ones dropped.
    static func splitPrompts(_ text: String) -> [String] {
        var prompts: [String] = []
        var current: [Substring] = []
        func flush() {
            let joined = current.joined(separator: "\n").trimmingCharacters(
                in: .whitespacesAndNewlines)
            if !joined.isEmpty { prompts.append(joined) }
            current.removeAll()
        }
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.trimmingCharacters(in: .whitespaces) == "---" {
                flush()
            } else {
                current.append(line)
            }
        }
        flush()
        return prompts
    }

    /// One greedy DFlash pass count over a known truth: how many tokens each
    /// verify pass commits (accepted drafts + 1). `draft` maps the committed
    /// prefix length to the block's drafted tokens; `commit` hands the newly
    /// committed positions to the drafter's context.
    static func simulate(
        truth: [Int32], promptCount: Int, block: Int,
        draft: (Int) throws -> [Int32], commit: (Range<Int>) throws -> Void
    ) rethrows -> [Int] {
        var produced: [Int] = []
        var start = promptCount
        // Only whole blocks with a full truth behind them count.
        while start + block <= truth.count {
            let drafted = try draft(start)
            var accepted = 0
            while accepted < drafted.count, drafted[accepted] == truth[start + 1 + accepted] {
                accepted += 1
            }
            let step = accepted + 1
            try commit(start..<(start + step))
            produced.append(step)
            start += step
        }
        return produced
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
    static func f2(_ value: Double) -> String { String(format: "%.2f", value) }

    struct Loaded {
        let runner: RealForwardRunner
        let tokenizer: GFTokenizer
        let context: MetalContext
        let prefill: PrefillRuntimeConfig
        let vocab: Int
        let samplingVocab: Int
        let softcap: Float
    }

    static func load(_ o: Options, maxContext: Int) async throws -> Loaded {
        let url = URL(fileURLWithPath: o.model)
        let identity = try ManifestReader.peekIdentity(directoryURL: url)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: url)
        let manifest = try ManifestReader.load(directoryURL: url, expecting: arch)
        let profile = ModelProfile.resolve(identity: identity)
        let slots = RuntimeConfiguration.expertCacheSlots(
            expertStrideBytes: manifest.expertStride, layers: manifest.arch.numLayers,
            budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
                profile.expertCacheBudgetBytes))
        let chunk =
            o.chunk ?? profile.prefillChunkTokens.map {
                RuntimeConfiguration.profilePrefillChunk($0, forContext: maxContext)
            } ?? RuntimeConfiguration.qwenLongPrefillChunkTokens
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: url, device: context.device, expecting: arch,
            streamingMode: .pread(slotCount: slots),
            integrityPolicy: .resolved(directoryURL: url))
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: slots, prefillChunkTokens: chunk, forceLogitsHead: true)
        try runtime.validate(maxContext: maxContext)
        let runner = try RealForwardRunner(
            model: model, context: context, maxContext: maxContext, runtimeConfiguration: runtime)
        if let refusal = runner.decisionReadoutRefusal {
            throw DecisionReadoutError.unsupported("\(refusal) (run with EMONE_PREFILL_ANE=off)")
        }
        let tokenizer = try await GFTokenizer.load(
            forModelDirectory: url, thinkingMode: o.thinking == "on" ? .on : .off)
        return Loaded(
            runner: runner, tokenizer: tokenizer, context: context,
            prefill: runtime.prefillConfig, vocab: model.config.vocabSize,
            samplingVocab: tokenizer.decodableVocabSize,
            softcap: Float(model.config.finalLogitSoftcap))
    }

    static func measure(_ o: Options, say: (String) -> Void) async throws -> Int32 {
        let drafter = try DFlashDrafterCPU(directory: URL(fileURLWithPath: o.drafter))
        let c = drafter.config
        say(
            "# drafter: \(c.layers) layers, hidden \(c.hidden), heads \(c.heads)/\(c.kvHeads)x"
                + "\(c.headDim), block \(c.blockSize), target layers \(c.targetLayerIDs), "
                + "mask \(c.maskTokenID), causal \(c.causal), window \(c.window)")
        let text = try String(contentsOfFile: o.prompts, encoding: .utf8)
        let prompts = splitPrompts(text)
        guard !prompts.isEmpty else { throw DecisionReadoutError.unsupported("no prompts") }
        let loaded = try await load(o, maxContext: 16_384)
        say(
            "# model \(o.model); \(prompts.count) prompts; max-new \(o.maxNew); "
                + "thinking \(o.thinking)")
        say("prompt\tpolicy\tP\tN\tagree\tpasses\ttau\tms_per_tok\tspeedup\taccept_hist")
        let policies = o.policies.isEmpty ? [.block(c.blockSize)] : o.policies
        var all: [String: Walk] = [:]
        var calibration = DraftCalibration()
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
            guard ids.count + o.maxNew + 64 < 16_384 else {
                say("# prompt \(index) skipped: \(ids.count) tokens is too long")
                continue
            }
            let walks = try await measurePrompt(
                ids, options: o, policies: policies, loaded: loaded, drafter: drafter,
                index: index, say: say)
            for (policy, walk) in walks {
                all[policy, default: Walk()].merge(walk)
                calibration.merge(walk.calibration)
            }
        }
        guard !all.isEmpty else { return 1 }
        for policy in policies {
            let walk = all[policy.description] ?? Walk()
            say("SUMMARY\tpolicy=\(policy)\t" + walk.summary(options: o))
        }
        say("CALIB\tprob_bin\tchecked\tmean_prob\taccept_rate")
        calibration.lines.forEach(say)
        return 0
    }

    /// One policy's walk: tokens committed and rows verified per pass, and the
    /// drafter's calibration over the drafts it checked.
    struct Walk {
        var produced: [Int] = []
        var rows: [Int] = []
        var calibration = DraftCalibration()

        mutating func merge(_ other: Walk) {
            produced += other.produced
            rows += other.rows
            calibration.merge(other.calibration)
        }

        var tau: Double { Double(produced.reduce(0, +)) / Double(max(1, produced.count)) }

        /// Milliseconds per committed token, when the options carry a cost.
        func msPerToken(options o: Options) -> Double? {
            guard let cost = o.cost, let decodeMs = o.decodeMs else { return nil }
            // Every pass drafts; a pass that verifies one row is a plain decode.
            let total = rows.reduce(0.0) { sum, r in
                sum + o.draftMs + (r == 1 ? decodeMs : cost.ms(rows: r))
            }
            return total / Double(max(1, produced.reduce(0, +)))
        }

        func summary(options o: Options) -> String {
            let f2 = DFlashAcceptCommand.f2
            let tokens = produced.reduce(0, +)
            let meanRows = Double(rows.reduce(0, +)) / Double(max(1, rows.count))
            var line =
                "passes=\(produced.count)\ttau=\(f2(tau))\ttokens=\(tokens)"
                + "\tmean_rows=\(f2(meanRows))"
            if let ms = msPerToken(options: o), let decodeMs = o.decodeMs {
                line += "\tms_per_tok=\(f2(ms))\tspeedup=\(f2(decodeMs / ms))"
            }
            return line
        }
    }

    static func measurePrompt(
        _ promptIDs: [Int32], options o: Options, policies: [DFlashPolicy], loaded: Loaded,
        drafter: DFlashDrafterCPU, index: Int, say: (String) -> Void
    ) async throws -> [String: Walk] {
        let runner = loaded.runner
        let c = drafter.config
        // 1. The greedy truth.
        await runner.resetSequence(slot: 0)
        let scratch = try RawCompletionScratch(
            context: loaded.context, vocab: loaded.vocab, samplingVocab: loaded.samplingVocab,
            logitSoftcap: loaded.softcap)
        let config = GenerationConfig(
            maxNewTokens: o.maxNew, temperature: 0, topK: nil, topP: nil, presencePenalty: 0,
            minP: 0, repetitionPenalty: 1, seed: 0)
        var generated: [Int32] = []
        _ = try await runRawCompletion(
            producer: runner, tokenizer: loaded.tokenizer, promptIds: promptIDs, config: config,
            context: loaded.context, scratch: scratch, prefillConfig: loaded.prefill
        ) { progress in
            if case .token(_, let id, _) = progress { generated.append(id) }
        }
        let truth = promptIDs + generated
        let p = promptIDs.count
        // Every walk stops where the longest block would run out of truth, so
        // the policies are compared over the same tokens.
        let horizon = policies.reduce(c.blockSize) { most, policy in
            if case .block(let k) = policy { return max(most, k) }
            return most
        }
        guard generated.count > horizon else {
            say("# prompt \(index): only \(generated.count) tokens generated; skipped")
            return [:]
        }

        // 2. Features and final rows at every position, from one prefill.
        await runner.resetSequence(slot: 0)
        try runner.armDecisionReadout(
            positions: Array(0..<truth.count), blockLayers: c.targetLayerIDs)
        let logitsBytes = loaded.vocab * MemoryLayout<Float>.stride
        guard
            let logits = loaded.context.device.makeBuffer(
                length: logitsBytes, options: .storageModeShared)
        else { throw DecisionReadoutError.unsupported("logits buffer allocation failed") }
        let readout: DecisionReadoutRows
        do {
            _ = try await runner.prefillChunked(
                tokens: truth[...], startPosition: 0, outputMode: .logits,
                config: loaded.prefill, into: logits, onProgress: { _ in })
            readout = try runner.finishDecisionReadoutRows()
        } catch {
            runner.disarmDecisionReadout()
            throw error
        }
        await runner.resetSequence(slot: 0)
        let features: [[Float]] = (0..<truth.count).map { position in
            readout.blocks.flatMap { $0[position] }
        }
        // Prefill's own next-token picks over the continuation, against decode's.
        let picks = try runner.probeHeadArgmax(Array(readout.final[(p - 1)..<(truth.count - 1)]))
        let agree = zip(picks, truth[p...]).filter { $0 == $1 }.count

        // 3. The DFlash walk, once per policy.
        let maskRow = try runner.probeEmbeddingRows([c.maskTokenID])[0]
        let tokenRows = try runner.probeEmbeddingRows(Array(truth[p...]))
        // The drafter's calibration is read from the first full-block walk only,
        // so no draft is counted twice.
        let calibrated = policies.first { $0.draftsFullBlock }
        var results: [String: Walk] = [:]
        for policy in policies {
            drafter.reset()
            drafter.appendContext(Array(features[0..<p]))
            var passRows: [Int] = []
            var calibration = DraftCalibration()
            let started = now()
            let blockRows: Int
            if case .block(let k) = policy { blockRows = k } else { blockRows = c.blockSize }
            let produced = try DFlashAcceptCommand.simulate(
                truth: truth, promptCount: p, block: horizon,
                draft: { start in
                    let block =
                        [tokenRows[start - p]] + Array(repeating: maskRow, count: blockRows - 1)
                    let top = try runner.probeHeadTop(drafter.draft(block))
                    if policy == calibrated {
                        for (i, pick) in top.enumerated() {
                            let matched = pick.id == truth[start + 1 + i]
                            calibration.record(prob: pick.prob, matched: matched)
                            if !matched { break }
                        }
                    }
                    let rows: Int
                    switch policy {
                    case .block(let k): rows = k
                    case .trunc(let k): rows = min(k, c.blockSize)
                    case .evict:
                        guard let cost = o.cost, let decodeMs = o.decodeMs else {
                            throw DecisionReadoutError.unsupported("evict needs --cost")
                        }
                        rows = DFlashPolicy.evictRows(
                            probs: top.map(\.prob), maxRows: c.blockSize, cost: cost,
                            decodeMs: decodeMs)
                    }
                    passRows.append(rows)
                    return Array(top.prefix(rows - 1).map(\.id))
                },
                commit: { range in drafter.appendContext(Array(features[range])) })
            let seconds = Double(now() - started) / 1e9
            let walk = Walk(produced: produced, rows: passRows, calibration: calibration)
            var histogram = [Int](repeating: 0, count: c.blockSize + 1)
            for step in walk.produced where step < histogram.count { histogram[step] += 1 }
            let hist = histogram.dropFirst().map(String.init).joined(separator: ",")
            let ms = walk.msPerToken(options: o).map(f2) ?? "-"
            let speedup =
                walk.msPerToken(options: o).flatMap { m in o.decodeMs.map { f2($0 / m) } } ?? "-"
            say(
                "\(index)\t\(policy)\t\(p)\t\(generated.count)\t\(agree)/\(picks.count)\t"
                    + "\(walk.produced.count)\t\(f2(walk.tau))\t\(ms)\t\(speedup)\t\(hist)"
                    + "\t(cpu drafter \(f2(seconds)) s)")
            results[policy.description] = walk
        }
        return results
    }
}
