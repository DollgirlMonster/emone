import Darwin
import Foundation
// `MemberImportVisibility`: `ServerArguments` exposes `ModelFamily` (an Emone
// type) and its `rawValue`, so this file names that module directly rather than
// relying on EmoneServerCore re-exporting it.
import Emone
import EmoneLiveTrace
import EmoneMenuBar
import EmoneMemory
import EmoneServerCore

let arguments: ServerArguments
do {
    arguments = try ServerArguments.parse(Array(CommandLine.arguments.dropFirst()))
} catch ServerArgumentError.help {
    print(ServerArguments.usage)
    exit(0)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n\n\(ServerArguments.usage)\n".utf8))
    exit(2)
}

// `--drafter`: a verify block is decode's arithmetic only on the verify-rows
// stages, and the drafter reads the target's features from a GPU prefill.
// Both switches are read once, at first use, so they are set before anything
// loads; a value the operator set is kept (and a conflicting one fails the
// load with its reason).
if arguments.drafter != nil {
    setenv("EMONE_VERIFY_ROWS", "1", 0)
    setenv("EMONE_PREFILL_ANE", "off", 0)
}

// A launcher parses stdout, so the catalog is the only thing written there;
// skipped directories go to stderr.
if arguments.catalogOnly, let directory = arguments.modelsDirectory {
    let catalog = ModelCatalog.scan(directory: URL(fileURLWithPath: directory))
    catalog.reportSkipped()
    do {
        FileHandle.standardOutput.write(try catalog.jsonData() + Data("\n".utf8))
        exit(0)
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
}

do {
    let signals = ServerTerminationSignals()
    // `--live-trace`: built here so what loads below is recorded, opened once the
    // server is ready (so the startup banner is printed normally) and closed as
    // soon as a termination signal arrives, before shutdown logs anything. nil,
    // with a one-line note on stderr, when this terminal cannot show it.
    ServerLiveTrace.install(
        arguments: arguments,
        nameOverride: arguments.modelsDirectory == nil ? arguments.modelIDOverride : nil)
    let modelURL = URL(fileURLWithPath: arguments.model).standardizedFileURL
    // Without --reasoning these are the --thinking / --reasoning-effort
    // values verbatim and nothing is read from disk; the router fits the
    // level per model itself, so it needs nothing from here.
    let reasoning =
        arguments.modelsDirectory == nil
        ? try arguments.singleModelReasoning(directory: modelURL)
        : (thinking: arguments.thinkingMode, effort: arguments.reasoningEffort)
    // Built lazily: the CPU engine serves an affine snapshot, which has no
    // manifest and would be rejected by a plan that expects an install.
    // Constructing it eagerly printed that rejection on every CPU launch.
    // Batched serving: one runner with this many KV/GDN slots, and a
    // coordinator that admits that many at once. `sessionSlots` caps the width
    // to one under MTP, and both the plan and the coordinator read it so they
    // cannot disagree.
    let concurrency = arguments.sessionSlots
    let makePlan = {
        ModelSessionPlan.from(
            arguments: arguments,
            modelDirectory: modelURL,
            thinking: reasoning.thinking,
            reasoningEffort: reasoning.effort,
            mtpModelDirectory: arguments.mtpModel.map {
                URL(fileURLWithPath: $0).standardizedFileURL
            },
            drafterDirectory: arguments.drafter.map {
                URL(fileURLWithPath: $0).standardizedFileURL
            })
    }

    let backend: any ServerInferenceBackend
    let facts: ModelSessionFacts
    var managed: ManagedModelBackend?
    var router: ModelRouter?
    /// The initial model's engine, set on the catalog path so the routing banner
    /// can name it beside `prompt_cache`: the two only make sense together,
    /// because a CPU entry has no cache and reports `.off` rather than the mode
    /// the server was asked for.
    var initialEngine: String?
    // The reasoning profile comes from an install's manifest, which a CPU
    // snapshot does not have. These models carry no reasoning-effort control
    // either, so the profile is the family's plain default.
    var reasoningProfile: ServerReasoningProfile?

    var systemOne: SystemOneService?
    if let modelsDirectory = arguments.modelsDirectory {
        var catalog = ModelCatalog.scan(directory: URL(fileURLWithPath: modelsDirectory))
        // --model may name a directory outside the models directory; it is
        // served beside the catalog rather than refused.
        var initial = catalog.entry(idOrPath: arguments.model)
        if initial == nil, FileManager.default.fileExists(atPath: modelURL.path) {
            initial = catalog.add(probing: modelURL)
        }
        catalog.reportSkipped()
        guard let initial else { throw ModelRouterError.notInCatalog(arguments.model) }
        let routing = try ModelRouter(
            catalog: catalog,
            initialModelID: initial.id,
            reasoning: arguments.requestedReasoningLevel,
            maximumContext: arguments.maxContext,
            ropeScalingMode: arguments.ropeScalingMode,
            loader: ModelRouter.standardLoader(arguments: arguments),
            idleTimeout: arguments.idleUnloadSeconds > 0
                ? .seconds(arguments.idleUnloadSeconds) : nil,
            sideModelIDs: catalog.sideModelIDs())
        if let package = catalog.systemOnePackage() {
            systemOne = try SystemOneService(
                package: package,
                idleTimeout: arguments.idleUnloadSeconds > 0
                    ? .seconds(arguments.idleUnloadSeconds) : nil)
            print(
                "System One: \(package.modelID) over \(package.base.id) at /v1/systemone "
                    + "(adapter \(package.adapter.lastPathComponent), loads on the first request)")
        }
        let sides = catalog.sideModelIDs().subtracting([initial.id]).sorted()
        if !sides.isEmpty {
            print("side models (beside the primary, own lane): \(sides.joined(separator: ", "))")
        }
        // Idle unloading implies deferring the first load, as on the
        // single-model path.
        if !arguments.managesResidency {
            try await routing.preload()
        }
        let gpu = catalog.entries.filter { $0.backend == .gpu }.count
        print(
            "catalog: \(catalog.entries.count) models (\(gpu) gpu, "
                + "\(catalog.entries.count - gpu) cpu) in \(catalog.directory.path); "
                + (arguments.managesResidency
                    ? "\(initial.id) loads on the first request" : "loaded \(initial.id)"))
        router = routing
        backend = routing
        initialEngine = initial.backend.rawValue
        facts = ModelSessionFacts(
            modelID: initial.id,
            prefillChunkTokens: 0,
            // The mode the initial model will really run,
            // not the one requested: the rule lives in
            // `initialPromptCacheMode` so the banner, the
            // residency line and a test all read the same
            // answer, and the CPU arm is testable without
            // a catalog on disk.
            promptCacheMode: ServerModelSession.initialPromptCacheMode(
                backend: initial.backend,
                requested: arguments.promptCacheMode,
                maxConcurrentSequences: concurrency))
        reasoningProfile = routing.servedModel(named: initial.id)?.reasoningProfile
    } else if arguments.cpu {
        // A different engine entirely: no Metal context, no expert
        // streaming, no prompt cache. Everything above it -- both API
        // surfaces, the memory subsystem, the watchdogs -- is unchanged,
        // which is the point of putting it behind the same protocol.
        let directory = URL(fileURLWithPath: arguments.model).standardizedFileURL
        let started = ContinuousClock.now
        let cpuBackend = try await CPUModelBackend(
            snapshotDirectory: directory,
            maximumContext: arguments.maxContext,
            resident: arguments.cpuResident,
            thinkingMode: reasoning.thinking)
        backend = cpuBackend
        let elapsed = started.duration(to: .now)
        let seconds =
            Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18
        let identifier =
            arguments.modelIDOverride
            ?? directory.lastPathComponent
        facts = ModelSessionFacts(
            modelID: identifier,
            prefillChunkTokens: 0,
            promptCacheMode: .off,
            expertCacheSlots: 0)
        print(
            String(
                format: "CPU engine: %@ %@in %.1fs, %d threads",
                identifier,
                cpuBackend.residentBytes > 0
                    ? "\(cpuBackend.residentBytes / 1_000_000) MB resident, " : "",
                seconds, cpuBackend.threads))
        reasoningProfile = ServerReasoningProfile(
            family: .qwen36,
            thinkingMode: reasoning.thinking,
            reasoningEffort: nil)
    } else if arguments.managesResidency {
        let plan = makePlan()
        // Reads manifest.json only; a bad --model still fails here at launch
        // rather than on the first request.
        facts = try plan.previewFacts(modelIDOverride: arguments.modelIDOverride)
        let residency = ManagedModelBackend(
            plan: plan,
            facts: facts,
            idleTimeout: arguments.idleUnloadSeconds > 0
                ? .seconds(arguments.idleUnloadSeconds) : nil)
        managed = residency
        backend = residency
    } else {
        let plan = makePlan()
        let session = try await plan.makeSession()
        backend = session
        facts = ModelSessionFacts(
            modelID: arguments.modelIDOverride ?? session.defaultModelID,
            prefillChunkTokens: session.prefillChunkTokens,
            promptCacheMode: session.promptCacheMode,
            expertCacheSlots: session.expertCacheSlots)
    }

    // The coordinator owns the "a client generation is in flight" signal, and
    // the resident side-engine reads it to choose its width, so it is built
    // here and handed to both.
    let coordinator = ServerCoordinator(
        queueLimit: arguments.queueLimit,
        width: concurrency)

    // Persistent memory wraps whatever backend was built: one decorator on
    // the way in, and nothing at all when it is disabled. The side-engine is
    // built inside, from `EMONE_SIDE_ENGINE` or the default install.
    let servingBackend = ServerMemoryFactory.wrap(
        backend,
        modelsDirectory: arguments.modelsDirectory,
        isClientGenerating: { coordinator.generating.isBusy })

    let server = EmoneHTTPServer(
        modelID: facts.modelID,
        queueLimit: arguments.queueLimit,
        maxConcurrentSequences: concurrency,
        backend: servingBackend,
        reasoningProfile: try reasoningProfile ?? makePlan().reasoningProfile(),
        router: router,
        coordinator: coordinator,
        systemOne: systemOne)
    _ = try await server.start(port: arguments.port)
    let diskCache =
        facts.promptCacheMode == .off
        ? "off" : arguments.promptCacheDiskDirectory ?? "off"
    let cacheMemoryMiB =
        facts.promptCacheMode == .off
        ? 0 : arguments.promptCacheMemoryMiB
    // Only stated when it can act: expiry releases a RAM copy to its SSD one.
    let ttlBanner =
        cacheMemoryMiB > 0 && arguments.promptCacheMemoryTTLSeconds > 0
            && arguments.promptCacheDiskDirectory != nil
        ? " prompt_cache_memory_ttl=\(arguments.promptCacheMemoryTTLSeconds)s" : ""
    let mtp = arguments.mtpModel == nil ? "off" : "on:\(arguments.mtpMemoryMiB)MiB"
    let dflash = arguments.drafter == nil ? "" : " dflash=on"
    let residencyBanner =
        arguments.managesResidency
        ? " lazy_load=on idle_unload=\(arguments.idleUnloadSeconds > 0 ? "\(arguments.idleUnloadSeconds)s" : "off")"
        : ""
    if let router {
        // Prefill chunk and expert slots belong to whichever install is
        // loaded, so the routing banner states the server's own settings. The
        // exception is `prompt_cache`, which belongs to the model: it reports
        // the initial model's engine and real mode, and the residency line
        // reports both again on every load and switch.
        let engine = initialEngine.map { " engine=\($0)" } ?? ""
        print(
            "EmoneServer \(ServerVersion.current) ready at http://127.0.0.1:\(arguments.port) models=\(router.servedModels.count) initial=\(facts.modelID)\(engine) context=\(backend.maximumContext) concurrency=\(concurrency) prompt_cache=\(facts.promptCacheMode.rawValue) reasoning=\(arguments.requestedReasoningLevel.rawValue) dynamic=on"
        )
    } else {
        print(
            "EmoneServer \(ServerVersion.current) ready at http://127.0.0.1:\(arguments.port) model=\(facts.modelID) context=\(backend.maximumContext) concurrency=\(concurrency) prefill_chunk=\(facts.prefillChunkTokens)\(facts.expertCacheSlots > 0 ? " expert_slots=\(facts.expertCacheSlots)" : "") prompt_cache=\(facts.promptCacheMode.rawValue) prompt_cache_memory_mib=\(cacheMemoryMiB)\(ttlBanner) prompt_cache_disk=\(diskCache) thinking=\(reasoning.thinking.rawValue) mtp=\(mtp)\(dflash)\(residencyBanner)"
        )
    }
    WatchdogConfiguration.shared.announce()
    if arguments.unloadDiscardsWarmCache {
        FileHandle.standardError.write(
            Data(
                ("warning: --idle-unload-seconds drops the in-memory prompt cache with "
                    + "the model; add --prompt-cache-disk <dir> so entries survive an "
                    + "unload, or the first request after each unload pays a full "
                    + "cold prefill\n").utf8))
    }

    ServerLiveTrace.current?.open()
    // The menu bar status item lives in this process: shown in a desktop
    // session unless --no-menu-bar, and gone when the server exits. Its Quit
    // sends this process SIGTERM, so it shuts down exactly as Ctrl-C does.
    if arguments.menuBar, StatusItem.desktopSessionAvailable {
        let modelID = facts.modelID
        let statusItem = StatusItem(
            activity: {
                let report = ServerStatusReport.current(model: modelID)
                return ServerActivity(
                    model: report.model, generating: report.phase != .idle,
                    tokensPerSecond: report.tokensPerSecond, memoryBytes: report.memoryBytes)
            },
            onQuit: { _ = kill(getpid(), SIGTERM) })
        StatusItem.runEventLoop(until: { _ = await signals.wait() })
        withExtendedLifetime(statusItem) {}
    } else {
        _ = await signals.wait()
    }
    // The view first: it hides the cursor and owns stdout and stderr, and
    // shutdown has things to say. Closing is what a Ctrl-C or SIGTERM must do.
    ServerLiveTrace.shutdown()
    try await server.shutdown()
    // After the server, so nothing is still writing: this flushes memory that
    // has not reached a session boundary and releases the workspace lock.
    if let memory = servingBackend as? MemoryBackend {
        await memory.shutDown()
    }
    // After the server, so the reaper cannot outlive it.
    await managed?.shutdown()
    await router?.shutdown()
    await signals.cancel()
} catch {
    // Put the terminal back before the error is printed on it.
    ServerLiveTrace.shutdown()
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
