import Foundation
import Emone

/// `--drafter`: DFlash speculative decoding in the server.
///
/// A DFlash drafter proposes a block of tokens from the target's own
/// features; the target verifies a prefix of it in one pass on decode's
/// arithmetic and keeps the drafts it would have picked itself, so a greedy
/// request gets plain greedy decode's tokens, only sooner. Everything else
/// (sampled, constrained or hidden-state requests, a prompt past the drafter's
/// context, a resume the drafter cannot follow) takes the plain runner, as
/// it would without the flag.
extension ServerModelSession {
    /// The longest context the drafter keeps. Its K/V cache costs about
    /// 24 KiB a position (six layers, fp16), and drafting stops paying well
    /// before this length, where the decoder steps aside to plain decode
    /// anyway; a generation that runs past it finishes on plain steps.
    static let drafterMaxContext = 32_768

    /// Loads the drafter in `directory` over `runner` and builds the decoder
    /// that drives them. Every routed expert is read in first: a verify block
    /// is decode's arithmetic only on the resident path, so until then the
    /// requests would all take the plain runner.
    static func makeDFlashDecoder(
        directory: URL, runner: RealForwardRunner, prefill: PrefillRuntimeConfig,
        samplingVocab: Int, logitSoftcap: Float, maxContext: Int
    ) async throws -> DFlashSpeculativeDecoder {
        let config = try DFlashDrafterConfig.read(directory.appendingPathComponent("config.json"))
        let settings = DFlashSpeculativeDecoder.Settings()
        let session = try runner.makeSpeculativeBlockSession(
            maxRows: settings.maxRows, featureLayers: config.targetLayerIDs,
            featureRowCapacity: prefill.chunkTokens, samplingVocab: samplingVocab,
            logitSoftcap: logitSoftcap)
        let drafter = try DFlashDrafter(
            directory: directory, runner: runner, session: session,
            maxContext: min(maxContext, drafterMaxContext), samplingVocab: samplingVocab)
        let started = Date()
        let warmedBefore = runner.totalResidentWarmedExperts
        await runner.warmResidentExpertsWhileIdle()
        let ready = try await runner.speculativeVerifyReady(rows: 2)
        let warmSeconds = String(format: "%.1f", Date().timeIntervalSince(started))
        var line = "Emone dflash drafter=\(directory.lastPathComponent) layers=\(config.layers) "
        line += "block=\(config.blockSize) context=\(drafter.maxContext) "
        line += "weights=\(drafter.weightFormat.rawValue) "
        line += "q4_projections=\(drafter.quantizedProjections) head_vocab=\(drafter.headVocab) "
        line += "aside=\(DFlashStepAside.Rule.configured.rawValue) "
        line += "concurrent=\(drafter.concurrent) skinny=\(drafter.skinnyKernel.rawValue) "
        line += "commit_layers=\(drafter.commitLayers) "
        line += "verify=\"\(RealForwardRunner.verifyKernelSettings)\" "
        line += "warm_experts=\(runner.totalResidentWarmedExperts &- warmedBefore) "
        line += "warm_s=\(warmSeconds) resident=\(ready ? "yes" : "no")"
        print(line)
        if !ready {
            FileHandle.standardError.write(
                Data(
                    ("Emone dflash: not every routed expert fits the expert cache, so "
                        + "requests decode plainly; raise --ram-budget to use the drafter\n")
                        .utf8))
        }
        // The costs are learnt while serving; the measured table and a plain
        // step's 14 ms (about 72 tok/s) are only where they start.
        return DFlashSpeculativeDecoder(
            runner: runner, drafter: drafter, prefill: prefill, settings: settings,
            table: .measuredPrior, decodeMs: 14, learnCosts: true)
    }

    /// Whether a greedy, unconstrained request decodes on the drafter: its
    /// prompt fits the drafter's context, it starts fresh or resumes where the
    /// drafter can follow (`canResume`), and every routed expert is resident.
    func dflashCanServe(
        _ decoder: DFlashSpeculativeDecoder, promptIDs: [Int32], start: RawCompletionStart
    ) async -> Bool {
        guard decoder.fits(promptTokens: promptIDs.count) else { return false }
        if case .resume(let cached) = start,
            !decoder.canResume(promptIds: promptIDs, cached: cached)
        {
            return false
        }
        return (try? await runner.speculativeVerifyReady(rows: 2)) ?? false
    }
}
