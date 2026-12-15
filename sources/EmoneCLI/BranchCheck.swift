import Foundation
import Metal
import Emone

/// `EmoneCLI branch-check`: does a branch point return the sequence exactly?
///
/// Per (N, M): prefill N tokens of the corpus and take a branch point; prefill
/// a 16-token probe from the point and keep its logits, then rewind. Run a
/// branch of M other tokens from the point and rewind again; prefill the same
/// probe. The two probe logits must be byte-identical: anything the branch
/// left behind in K/V, the Gated-DeltaNet state, the sparse indexer or the
/// n-gram window shows up as a difference. The branch is run twice, so a
/// point survives more than one use. N not a multiple of the indexer's
/// compression ratio puts the point inside a pooled block.
///
/// `EMONE_DIAG_BRANCH_SKIP_EXTRAS=1` restores K/V and GDN only: on a model
/// with an indexer or an n-gram block the check must then fail.
public enum BranchCheckCommand {
    public static let usage = """
        usage: EmoneCLI branch-check --model <install> --corpus <text file>
                 [--ns 1001,1024,3003] [--ms 70,300] [--chunk <tokens>]
        """

    struct Options {
        var model = ""
        var corpus = ""
        var ns = [1_001, 1_024, 3_003]
        var ms = [70, 300]
        var chunk: Int?
    }

    static func parse(_ argv: [String]) -> Options? {
        var o = Options()
        var index = 0
        func ints(_ value: String) -> [Int]? {
            let parsed = value.split(separator: ",").compactMap { Int($0) }
            return parsed.isEmpty || parsed.contains(where: { $0 < 1 }) ? nil : parsed
        }
        while index + 1 < argv.count {
            let value = argv[index + 1]
            switch argv[index] {
            case "--model": o.model = value
            case "--corpus": o.corpus = value
            case "--ns": guard let v = ints(value) else { return nil }; o.ns = v.sorted()
            case "--ms": guard let v = ints(value) else { return nil }; o.ms = v
            case "--chunk": guard let v = Int(value), v >= 32 else { return nil }; o.chunk = v
            default: return nil
            }
            index += 2
        }
        guard index == argv.count, !o.model.isEmpty, !o.corpus.isEmpty else { return nil }
        return o
    }

    public static func run(_ argv: [String]) async -> Int32 {
        guard let o = parse(argv) else {
            FileHandle.standardError.write(Data("\(usage)\n".utf8))
            return 2
        }
        do {
            return try await check(o)
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            return 1
        }
    }

    // lint:allow-long one check: load, then per N prefill, probe, branch twice, re-probe
    static func check(_ o: Options) async throws -> Int32 {
        let url = URL(fileURLWithPath: o.model)
        let identity = try ManifestReader.peekIdentity(directoryURL: url)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: url)
        let manifest = try ManifestReader.load(directoryURL: url, expecting: arch)
        let profile = ModelProfile.resolve(identity: identity)
        let slots = RuntimeConfiguration.expertCacheSlots(
            expertStrideBytes: manifest.expertStride, layers: manifest.arch.numLayers,
            budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
                profile.expertCacheBudgetBytes))
        let probeCount = 16
        let maxContext = (o.ns.last ?? 0) + max(o.ms.max() ?? 0, probeCount) + 512
        let chunk =
            o.chunk
            ?? profile.prefillChunkTokens.map {
                RuntimeConfiguration.profilePrefillChunk($0, forContext: maxContext)
            } ?? RuntimeConfiguration.qwenLongPrefillChunkTokens
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: url, device: context.device, expecting: arch,
            streamingMode: .pread(slotCount: slots),
            integrityPolicy: .resolved(directoryURL: url))
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: slots, prefillChunkTokens: chunk, forceLogitsHead: true)
        try runtime.validate(
            maxContext: maxContext, nativeContext: model.config.nativeContextTokens)
        let runner = try RealForwardRunner(
            model: model, context: context, maxContext: maxContext, runtimeConfiguration: runtime)
        if let refusal = runner.branchPointRefusal {
            throw DecisionReadoutError.unsupported("\(refusal) (run with EMONE_PREFILL_ANE=off)")
        }
        print(
            "# \(identity.family.rawValue) chunk=\(chunk) maxContext=\(maxContext)"
                + (RealForwardRunner.diagnosticBranchSkipExtras
                    ? " SKIP_EXTRAS (negative control)" : ""))

        let text = try String(contentsOfFile: o.corpus, encoding: .utf8)
        let ids = try await FastPathCommand.tokens(
            text, model: url, need: (o.ns.last ?? 0) + (o.ms.max() ?? 0) + probeCount)
        // The branch reads from the corpus's end, the probe from just past N.
        let branchPool = ids.suffix(o.ms.max() ?? 0)
        let config = runtime.prefillConfig
        let vocabBytes = model.config.vocabSize * MemoryLayout<Float>.stride
        guard
            let logits = context.device.makeBuffer(length: vocabBytes, options: .storageModeShared)
        else { throw DecisionReadoutError.unsupported("logits buffer allocation failed") }

        func prefill(_ tokens: ArraySlice<Int32>, from: Int) async throws {
            _ = try await runner.prefillChunked(
                tokens: tokens, startPosition: from, outputMode: .logits, config: config,
                into: logits, onProgress: { _ in })
        }
        func probe(_ tokens: ArraySlice<Int32>, at point: DecisionBranchPoint) async throws -> Data
        {
            memset(logits.contents(), 0, vocabBytes)
            try await prefill(tokens, from: point.position)
            let bytes = Data(bytes: logits.contents(), count: vocabBytes)
            try await runner.restoreDecisionBranchPoint(point)
            return bytes
        }

        var failures = 0
        var held = 0
        for n in o.ns {
            try await prefill(ids[held..<n], from: held)
            held = n
            let point = try await runner.makeDecisionBranchPoint()
            let probeTokens = ids[n..<(n + probeCount)]
            let reference = try await probe(probeTokens, at: point)
            for m in o.ms {
                for pass in 1...2 {
                    try await prefill(branchPool.prefix(m), from: n)
                    try await runner.restoreDecisionBranchPoint(point)
                    let after = try await probe(probeTokens, at: point)
                    let verdict = describe(reference, after, vocab: model.config.vocabSize)
                    if verdict != "identical" { failures += 1 }
                    print("N=\(n)\tM=\(m)\tpass=\(pass)\t\(verdict)")
                }
            }
        }
        print(failures == 0 ? "PASS" : "FAIL (\(failures) differ)")
        return failures == 0 ? 0 : 1
    }

    /// "identical", or how far the second logits are from the first.
    static func describe(_ reference: Data, _ other: Data, vocab: Int) -> String {
        guard reference != other else { return "identical" }
        // The logits head writes fp16, vocab entries from the start.
        let a = reference.withUnsafeBytes { Array($0.bindMemory(to: Float16.self).prefix(vocab)) }
        let b = other.withUnsafeBytes { Array($0.bindMemory(to: Float16.self).prefix(vocab)) }
        var differ = 0
        var worst: Float = 0
        for i in 0..<min(a.count, b.count) where a[i].bitPattern != b[i].bitPattern {
            differ += 1
            worst = max(worst, abs(Float(a[i]) - Float(b[i])))
        }
        let argmaxA = a.indices.max(by: { a[$0] < a[$1] }) ?? -1
        let argmaxB = b.indices.max(by: { b[$0] < b[$1] }) ?? -1
        return "DIFFER \(differ) logits, max |diff| \(worst), argmax \(argmaxA) vs \(argmaxB)"
    }
}
