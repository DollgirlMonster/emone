import Foundation
import Emone
import EmoneLiveTrace

/// What the HTTP layer needs to validate a request for one model before that
/// model is resident: the omitted-sampling defaults, the max_tokens bound and
/// the reasoning profile all belong to the model a request names, not to
/// whichever one happens to be loaded.
public struct ServedModel: Sendable, Equatable {
    public let id: String
    public let displayName: String
    public let maximumContext: Int
    public let sampling: GenerationDefaults.Sampling
    public let reasoningProfile: ServerReasoningProfile

    public init(
        id: String, displayName: String, maximumContext: Int,
        sampling: GenerationDefaults.Sampling,
        reasoningProfile: ServerReasoningProfile
    ) {
        self.id = id
        self.displayName = displayName
        self.maximumContext = maximumContext
        self.sampling = sampling
        self.reasoningProfile = reasoningProfile
    }
}

/// A backend that serves several models by name. Kept apart from
/// `ServerInferenceBackend` for the reason `ResidencyManaging` is: one backend
/// routes, and every other conformer would carry a member that answers "not me".
public protocol ModelRouting: Sendable {
    /// Every model a request may name, in listing order.
    var servedModels: [ServedModel] { get }
    /// Whether `id` (a served id) is a side model: resident beside the
    /// primary rather than swapped in for it, and admitted on its own lane so
    /// a title request does not queue behind the primary's reply.
    func isSideModel(_ id: String) -> Bool
}

extension ModelRouting {
    public func isSideModel(_ id: String) -> Bool { false }
}

extension ModelRouting {
    /// The model a request's `model` field names, or nil for an unknown name.
    /// An exact id wins over the "<model>-fast" alias, so a catalog id that
    /// itself ends in "-fast" stays reachable.
    public func servedModel(named name: String) -> ServedModel? {
        if let exact = servedModels.first(where: { $0.id == name }) { return exact }
        guard name.hasSuffix("-fast") else { return nil }
        let base = String(name.dropLast("-fast".count))
        return servedModels.first { $0.id == base }
    }
}

/// The reasoning one model runs under for the server-wide level.
public struct ReasoningChoice: Sendable, Equatable {
    public let requested: ReasoningLevel
    public let effective: ReasoningLevel
    public let thinking: ModelThinkingMode
    public let effort: ModelReasoningEffort?
}

/// Fits one server-wide reasoning level to models that expose different ones.
///
/// The level is chosen once for the server and the models under it differ:
/// Qwen 3.6 has an on/off switch, Qwen3.8-Flash-Next has effort levels and no
/// bare "on". Refusing to load a model because the level does not map exactly
/// would make `--reasoning` useless with a mixed catalog, so each model gets
/// the closest thing its template defines.
public enum ReasoningFallback {
    /// `whenOn` is what the model's template does when thinking is switched
    /// on with no effort named; `ModelCatalog.Kind.levelWhenOn` supplies it.
    public static func effectiveLevel(
        _ requested: ReasoningLevel,
        supported: [ReasoningLevel],
        whenOn: ReasoningLevel? = nil
    ) -> ReasoningLevel {
        if supported.contains(requested) || requested == .off { return requested }
        let efforts = supported.filter { $0 != .off && $0 != .on }
        // An on/off model: any effort means "think".
        guard !efforts.isEmpty else { return supported.contains(.on) ? .on : .off }
        // "On" for an effort model: the template's own default, extra high
        // for Qwen3.8. That is what --thinking on has always loaded on a
        // single-model server, and the same flag must not think less because
        // the server was started with a catalog. The middle effort is left
        // only for a caller that cannot say what the template does.
        if requested == .on {
            if let whenOn, efforts.contains(whenOn) { return whenOn }
            return efforts[(efforts.count - 1) / 2]
        }
        // An effort the model lacks: the nearest one it has, ties to the
        // cheaper, since a client that wanted more can ask for it by name.
        let order = ReasoningLevel.allCases
        let rank = { (level: ReasoningLevel) in order.firstIndex(of: level) ?? 0 }
        let target = rank(requested)
        return efforts.min { lhs, rhs in
            let left = abs(rank(lhs) - target)
            let right = abs(rank(rhs) - target)
            return left == right ? rank(lhs) < rank(rhs) : left < right
        } ?? .on
    }

    public static func choice(
        for kind: ModelCatalog.Kind,
        requested: ReasoningLevel
    ) throws -> ReasoningChoice {
        let effective = effectiveLevel(
            requested, supported: kind.supportedReasoningLevels,
            whenOn: kind.levelWhenOn)
        let runtime = try kind.runtimeReasoning(for: effective)
        return ReasoningChoice(
            requested: requested, effective: effective,
            thinking: runtime.thinking, effort: runtime.effort)
    }
}

public enum ModelRouterError: Error, CustomStringConvertible {
    case notInCatalog(String)

    public var description: String {
        switch self {
        case .notInCatalog(let model):
            "\(model) is not a model the catalog can serve; run with --catalog to list them"
        }
    }
}

/// Serves every catalog model through one server, keeping at most one primary
/// resident, plus any *side* models beside it.
///
/// Side models (`sideModelIDs`: small models for titles and one-word answers)
/// never take the primary's place. Each has its own slot -- loaded on its first
/// request, released after the same idle window -- so asking the 0.8B for a
/// title neither evicts the 35B nor waits for it to unload.
///
/// A request names its model; if that is not the resident one, the router
/// waits for in-flight work on the resident model to drain, releases it, and
/// loads the requested one. It never holds two: on a 26 GB machine two 35B
/// models would swap, so the old weights are dropped before the new ones are
/// mapped, and a switch costs a full load.
///
/// The HTTP coordinator already runs one generation at a time, so a switch
/// normally happens inside that serialised section with nothing else running.
/// The router does not rely on it: token counting and memory consolidation
/// reach the backend outside the coordinator, so residency is guarded here by
/// an in-flight count, exactly as `ManagedModelBackend` guards its unloads.
public actor ModelRouter: ServerInferenceBackend, ResidencyManaging, PromptTokenCounting,
    ContinuationScoring,
    ModelRouting
{
    /// Builds a backend for one catalog entry. Injectable so switching can be
    /// tested against stubs without a model on disk.
    public typealias Loader =
        @Sendable (ModelCatalog.Entry, ReasoningChoice) async throws -> any ServerInferenceBackend
    /// Counts a request's prompt tokens for a model that is not resident,
    /// from its tokenizer alone. Injectable for the same reason.
    public typealias Counter =
        @Sendable (ModelCatalog.Entry, ReasoningChoice, ValidatedChatRequest) async throws -> Int

    public nonisolated let servedModels: [ServedModel]
    public nonisolated let initialModelID: String
    private nonisolated let initial: ServedModel
    private nonisolated let entries: [String: ModelCatalog.Entry]
    private nonisolated let choices: [String: ReasoningChoice]
    private let loader: Loader
    private let counter: Counter
    /// Release the resident model after this long with no request, or nil to
    /// keep it until a request names another. Same policy as
    /// `ManagedModelBackend`'s, applied to whichever model is resident.
    private let idleTimeout: Duration?

    /// The protocol's single-model view, answered for the model loaded first.
    /// The HTTP layer asks `servedModel(named:)` instead once it routes.
    public nonisolated var maximumContext: Int { initial.maximumContext }
    public nonisolated var samplingDefaults: GenerationDefaults.Sampling { initial.sampling }

    private struct Resident {
        let id: String
        let backend: any ServerInferenceBackend
    }

    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Never>
    }

    private var resident: Resident?
    /// Callers currently using the resident backend. Non-zero blocks a switch.
    private var inFlight = 0
    /// A load is running; nothing is resident until it finishes.
    private var switching = false
    /// Callers waiting to switch away from the resident model. While any wait,
    /// new work for the resident model queues behind them rather than keeping
    /// the in-flight count above zero forever.
    private var pendingSwitches = 0
    private var waiters: [Waiter] = []
    private var lastActivity = ContinuousClock.now
    private var reaper: Task<Void, Never>?
    /// Served ids (aliases included) that live in side slots.
    private nonisolated let sideIDs: Set<String>
    private var sides: [String: IdleResident<any ServerInferenceBackend>] = [:]

    /// What the reaper should do next; see `ManagedModelBackend.ReaperStep`.
    enum ReaperStep: Equatable {
        case sleep(Duration)
        case stop
    }

    public init(
        catalog: ModelCatalog,
        initialModelID: String,
        reasoning: ReasoningLevel,
        maximumContext: Int,
        ropeScalingMode: RuntimeRoPEScalingMode = .none,
        loader: @escaping Loader,
        counter: @escaping Counter = ModelRouter.standardCounter,
        idleTimeout: Duration? = nil,
        sideModelIDs: Set<String> = []
    ) throws {
        var served: [ServedModel] = []
        var choices: [String: ReasoningChoice] = [:]
        var entries: [String: ModelCatalog.Entry] = [:]
        /// Registers an entry under its own id, and remembers it for the
        /// `/v1/models` listing only once per install.
        func register(_ entry: ModelCatalog.Entry, into servedList: inout [ServedModel]) throws {
            let choice = try ReasoningFallback.choice(for: entry.kind, requested: reasoning)
            choices[entry.id] = choice
            entries[entry.id] = entry
            servedList.append(
                ServedModel(
                    id: entry.id,
                    displayName: entry.name,
                    maximumContext: Self.context(
                        for: entry, configured: maximumContext,
                        ropeScalingMode: ropeScalingMode),
                    sampling: entry.sampling,
                    reasoningProfile: Self.profile(for: entry, choice: choice)))
        }
        for entry in catalog.entries {
            try register(entry, into: &served)
            // Every engine the install can be served by, named by a suffix, so
            // one request can ask for the CPU copy of a dense model and the
            // next for the GPU one: `qwen3.5-2b_4-Bit@cpu`. The aliases share
            // the install and are listed beside it.
            for engine in entry.engines {
                let aliasID = "\(entry.id)@\(engine.rawValue)"
                guard aliasID != entry.id,
                    let alias = entry.served(by: engine, id: aliasID)
                else { continue }
                // A single-engine install gets the alias so the explicit
                // spelling resolves, but it is not *listed*: it names the same
                // engine as the bare id, and two entries for one model in
                // `/v1/models` is noise. A second engine is a real choice and
                // is listed.
                if entry.engines.count > 1, engine != entry.backend {
                    try register(alias, into: &served)
                } else {
                    let choice = try ReasoningFallback.choice(
                        for: alias.kind,
                        requested: reasoning)
                    choices[alias.id] = choice
                    entries[alias.id] = alias
                }
            }
        }
        guard let initial = served.first(where: { $0.id == initialModelID }) else {
            throw ModelRouterError.notInCatalog(initialModelID)
        }
        self.servedModels = served
        self.initialModelID = initialModelID
        self.initial = initial
        self.entries = entries
        self.choices = choices
        self.loader = loader
        self.counter = counter
        self.idleTimeout = idleTimeout
        // The model the server was started with is the primary even when it is
        // one that would otherwise be a side model.
        // Engine aliases (`<id>@cpu`) follow their install.
        let withAliases = sideModelIDs.union(
            entries.keys.filter { key in
                sideModelIDs.contains(where: { key.hasPrefix($0 + "@") })
            })
        self.sideIDs = withAliases.intersection(entries.keys).subtracting([initialModelID])
    }

    public nonisolated func isSideModel(_ id: String) -> Bool { sideIDs.contains(id) }

    /// The side slot for a request's model, made on first use; nil for the
    /// primary path.
    private func sideSlot(_ requested: String?) -> IdleResident<any ServerInferenceBackend>? {
        guard let requested, let served = servedModel(named: requested),
            sideIDs.contains(served.id),
            let entry = entries[served.id], let choice = choices[served.id]
        else { return nil }
        if let existing = sides[served.id] { return existing }
        let loader = self.loader
        let made = IdleResident<any ServerInferenceBackend>(
            name: "\(served.id) (side)", idleTimeout: idleTimeout,
            loader: { try await Task { try await loader(entry, choice) }.value })
        sides[served.id] = made
        return made
    }

    /// Mirrors the clamp each engine applies at load, so validation bounds
    /// max_tokens by the context the request will actually get: the GPU
    /// engine's per-model native limit (read from the manifest), the CPU
    /// engine's ceiling.
    static func context(
        for entry: ModelCatalog.Entry, configured: Int,
        ropeScalingMode: RuntimeRoPEScalingMode = .none
    ) -> Int {
        switch entry.backend {
        case .gpu:
            RuntimeConfiguration.servedContext(
                requested: configured, ropeScalingMode: ropeScalingMode,
                nativeContext: ArchConfig.nativeContextTokens(directoryURL: entry.path)
                    ?? configured)
        case .cpu:
            min(
                configured, entry.contextLimit ?? CPUModelBackend.contextCeiling,
                CPUModelBackend.contextCeiling)
        }
    }

    /// A CPU family's template has the binary switch Qwen 3.6 has, so it is
    /// validated as that family, as the single-model CPU path already does.
    static func profile(
        for entry: ModelCatalog.Entry,
        choice: ReasoningChoice
    ) -> ServerReasoningProfile {
        let family: ModelFamily
        switch entry.kind {
        case .gpu(let gpuFamily): family = gpuFamily
        case .cpu: family = .qwen36
        }
        return ServerReasoningProfile(
            family: family, thinkingMode: choice.thinking,
            reasoningEffort: choice.effort)
    }

    public func reasoningChoice(for id: String) -> ReasoningChoice? { choices[id] }

    // MARK: - ServerInferenceBackend

    /// A request with no model -- the engine's own, such as memory
    /// consolidation -- runs on whatever is resident rather than forcing a load.
    public func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        if let side = sideSlot(request.model) {
            return try await side.use { try await $0.generate(request, onEvent: onEvent) }
        }
        let active = try await acquire(request.model)
        defer { release() }
        return try await active.generate(request, onEvent: onEvent)
    }

    /// A count is a question about text, not a reason to switch. One naming
    /// a model that is not resident is answered from that model's tokenizer
    /// and the resident model stays loaded; routing it like a generation
    /// made the next generation pay a full reload for a number.
    public func countPromptTokens(_ request: ValidatedChatRequest) async throws -> Int {
        if let side = sideSlot(request.model), let model = request.model,
            let served = servedModel(named: model)
        {
            // Never loads a side model for a count, the same rule as below.
            if let loaded = await side.loadedValue as? any PromptTokenCounting {
                return try await loaded.countPromptTokens(request)
            }
            guard let entry = entries[served.id], let choice = choices[served.id] else {
                throw ServerRequestError.unknownModel
            }
            return try await counter(entry, choice, request)
        }
        let target = request.model ?? resident?.id ?? initialModelID
        if target != resident?.id, let entry = entries[target], let choice = choices[target] {
            return try await counter(entry, choice, request)
        }
        let active = try await acquire(request.model)
        defer { release() }
        guard let counting = active as? any PromptTokenCounting else {
            throw ServerRequestError.unsupportedOperation("count_tokens")
        }
        return try await counting.countPromptTokens(request)
    }

    /// Scoring runs on the model it names, loading it like a generation would:
    /// unlike a count, it needs the weights.
    public func score(_ request: ScoreRequest) async throws -> ScoreResult {
        if let side = sideSlot(request.model) {
            guard let loaded = await side.loadedValue as? any ContinuationScoring else {
                throw ServerRequestError.unsupportedOperation("score")
            }
            return try await loaded.score(request)
        }
        let active = try await acquire(request.model)
        defer { release() }
        guard let scoring = active as? any ContinuationScoring else {
            throw ServerRequestError.unsupportedOperation("score")
        }
        return try await scoring.score(request)
    }

    /// Loads the initial model, so a server that was not asked to defer pays
    /// the load at startup rather than on the first request.
    public func preload() async throws {
        _ = try await acquire(initialModelID)
        release()
    }

    // MARK: - ResidencyManaging

    /// Releases the resident model once in-flight work drains. The next
    /// request loads whichever model it names.
    public func unload() async -> Bool {
        var releasedSide = false
        for side in sides.values where await side.unloadNow() { releasedSide = true }
        guard resident != nil || switching else { return releasedSide }
        while resident != nil || switching {
            if !switching, inFlight == 0, let released = resident {
                resident = nil
                ServerLog.residency("unloaded \(released.id)")
                return true
            }
            if Task.isCancelled { return false }
            await waitForTurn()
        }
        return false
    }

    public func shutdown() {
        reaper?.cancel()
        reaper = nil
        resident = nil
        let slots = Array(sides.values)
        sides.removeAll()
        Task { for slot in slots { await slot.shutdown() } }
    }

    /// Ids of the side models loaded right now, for the readiness view and tests.
    public func residentSideModelIDs() async -> [String] {
        var loaded: [String] = []
        for (id, slot) in sides where await slot.isLoaded { loaded.append(id) }
        return loaded.sorted()
    }

    public var residentModelID: String? { resident?.id }

    // MARK: - Residency

    /// Marks the caller in flight on the backend for `requested`, switching to
    /// it first when it is not resident. Every exit that does not return a
    /// backend leaves the in-flight count untouched.
    private func acquire(_ requested: String?) async throws -> any ServerInferenceBackend {
        let target = requested ?? resident?.id ?? initialModelID
        guard let entry = entries[target], let choice = choices[target] else {
            throw ServerRequestError.unknownModel
        }
        while true {
            try Task.checkCancellation()
            if let resident, resident.id == target, !switching, pendingSwitches == 0 {
                inFlight += 1
                lastActivity = .now
                return resident.backend
            }
            if resident?.id != target, !switching, inFlight == 0 {
                return try await switchTo(entry, choice: choice)
            }
            if resident?.id == target {
                await waitForTurn()
                continue
            }
            pendingSwitches += 1
            await waitForTurn()
            pendingSwitches -= 1
            if Task.isCancelled {
                // Work for the resident model may be queued behind this
                // switch; with it abandoned they must re-check, not sleep on.
                wakeWaiters()
                throw CancellationError()
            }
        }
    }

    private func switchTo(
        _ entry: ModelCatalog.Entry,
        choice: ReasoningChoice
    ) async throws -> any ServerInferenceBackend {
        switching = true
        defer {
            switching = false
            wakeWaiters()
        }
        if let previous = resident {
            // Dropped before the next model is mapped: this reference is the
            // last one, so the old weights are gone before the new ones load.
            resident = nil
            ServerLog.residency("unloaded \(previous.id) to load \(entry.id)")
        }
        ServerLiveTrace.current?.modelLoading(entry.id)
        // Unstructured, so a client that disconnects mid-load does not abort a
        // load that the requests queued behind it are waiting for.
        let loader = self.loader
        let loaded: any ServerInferenceBackend
        do {
            loaded = try await Task { try await loader(entry, choice) }.value
        } catch {
            ServerLiveTrace.current?.modelLoadFailed()
            throw error
        }
        resident = Resident(id: entry.id, backend: loaded)
        inFlight += 1
        lastActivity = .now
        startReaper()
        let fitted =
            choice.effective == choice.requested
            ? "" : " (server level \(choice.requested.rawValue))"
        ServerLog.residency(
            "loaded \(entry.id) on the \(entry.backend.rawValue)"
                + ServerLog.promptCacheField(for: loaded)
                + " reasoning=\(choice.effective.rawValue)\(fitted)")
        return loaded
    }

    private func release() {
        inFlight -= 1
        // Measured from when a request finished, so a long generation does not
        // count against the idle window.
        lastActivity = .now
        if inFlight == 0 { wakeWaiters() }
    }

    /// Decides the reaper's next action. Split out so the policy is testable
    /// without waiting on real time.
    func reaperStep(now: ContinuousClock.Instant = .now) -> ReaperStep {
        guard let idleTimeout, resident != nil else { return .stop }
        // A request in flight or a load in progress: the idle clock is not
        // running, so check again no sooner than a full timeout from now.
        guard inFlight == 0, !switching else { return .sleep(idleTimeout) }
        let idleFor = now - lastActivity
        guard idleFor >= idleTimeout else { return .sleep(idleTimeout - idleFor) }
        return .stop
    }

    private func startReaper() {
        guard idleTimeout != nil, reaper == nil else { return }
        reaper = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                switch await self.reaperStep() {
                case .sleep(let duration):
                    try? await Task.sleep(for: duration)
                case .stop:
                    await self.unloadIfIdle()
                    return
                }
            }
        }
    }

    /// Releases the resident model if it is still idle. Re-checks under actor
    /// isolation because the reaper's decision was made before its sleep.
    private func unloadIfIdle() {
        reaper = nil
        // A manual unload or a shutdown already released it; restarting the
        // countdown would spawn a reaper that finds nothing and respawns.
        guard let released = resident else { return }
        guard case .stop = reaperStep() else {
            startReaper()
            return
        }
        resident = nil
        ServerLog.residency("unloaded \(released.id)")
    }

    private func waitForTurn() async {
        let id = UUID()
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                // Checked here, on the actor, so a cancellation that landed
                // before this waiter was queued cannot leave it asleep.
                if Task.isCancelled {
                    continuation.resume()
                } else {
                    waiters.append(Waiter(id: id, continuation: continuation))
                }
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        waiters.remove(at: index).continuation.resume()
    }

    /// Every waiter re-checks its own condition, so waking all of them is
    /// always safe; the ones that still cannot proceed queue again.
    private func wakeWaiters() {
        let woken = waiters
        waiters.removeAll()
        for waiter in woken {
            waiter.continuation.resume()
        }
    }

    // MARK: - Test hooks

    var inFlightCount: Int { inFlight }
    var waiterCount: Int { waiters.count }
    var hasReaper: Bool { reaper != nil }

    /// Pretend the last activity happened `duration` ago, so idle policy can be
    /// tested without sleeping.
    func backdateActivity(by duration: Duration) {
        lastActivity = .now - duration
    }
}

extension ModelRouter {
    /// Loads entries the way the single-model paths do: a GPU install through
    /// `ModelSessionPlan` with every server flag, a CPU snapshot through
    /// `CPUModelBackend`. Reasoning comes from the router, fitted per model.
    public static func standardLoader(arguments: ServerArguments) -> Loader {
        let metal = SharedMetalContext()
        return { entry, reasoning in
            switch entry.kind {
            case .gpu:
                // One plan factory for both front ends: a loader-built plan
                // that drops a field is how `slots` silently stayed at one on
                // the catalog path while the coordinator admitted four.
                let plan = ModelSessionPlan.from(
                    arguments: arguments,
                    modelDirectory: entry.path,
                    thinking: reasoning.thinking,
                    reasoningEffort: reasoning.effort,
                    mtpModelDirectory: nil)
                return try await plan.makeSession(reusingContext: try await metal.context())
            case .cpu:
                return try await CPUModelBackend(
                    snapshotDirectory: entry.path,
                    maximumContext: arguments.maxContext,
                    resident: arguments.cpuResident,
                    thinkingMode: reasoning.thinking)
            }
        }
    }
}

extension ModelRouter {
    /// Counts with the named model's tokenizer, rendered as its engine
    /// renders a prompt, without loading any weights.
    public static let standardCounter: Counter = { entry, choice, request in
        switch entry.kind {
        case .gpu:
            guard let folder = GFTokenizer.tokenizerFolder(forModelDirectory: entry.path) else {
                throw GFTokenizerError.missingToolTemplate
            }
            let tokenizer = try await GFTokenizer.load(
                from: folder,
                thinkingMode: choice.thinking,
                reasoningEffort: choice.effort)
            return try ServerModelSession.promptTokenCount(request, tokenizer: tokenizer)
        case .cpu:
            // The folder, not the model directory: a `.gturbo` install keeps
            // `tokenizer.json` in a `tokenizer/` sidecar, so handing
            // `load(from:)` the model directory fails for every installed CPU
            // model (the GPU branch above resolves the same way).
            guard
                let folder = GFTokenizer.resolvedTokenizerFolder(
                    forModelDirectory: entry.path)
            else {
                throw GFTokenizerError.missingToolTemplate
            }
            let tokenizer = try await GFTokenizer.load(
                from: folder,
                thinkingMode: choice.thinking)
            return try CPUModelBackend.promptTokenCount(request, tokenizer: tokenizer)
        }
    }
}

/// One Metal context for the process, built on the first GPU load. A command
/// queue has no deinit-safe teardown (see `MetalContext.deinit`) and the
/// shader library is costly to compile, so every switch reuses it.
private actor SharedMetalContext {
    private var built: MetalContext?

    func context() throws -> MetalContext {
        if let built { return built }
        let context = try MetalContext()
        built = context
        return context
    }
}

extension ServerArguments {
    /// The thinking settings a single-model server loads with. Without
    /// `--reasoning` these are the `--thinking` / `--reasoning-effort` values
    /// verbatim, as before; with it, the level is fitted to the model's family
    /// exactly as the router fits it.
    public func singleModelReasoning(
        directory: URL
    ) throws -> (thinking: ModelThinkingMode, effort: ModelReasoningEffort?) {
        guard let reasoningLevel else { return (thinkingMode, reasoningEffort) }
        let kind: ModelCatalog.Kind =
            cpu
            ? .cpu(try ModelCatalog.snapshotFamily(directory))
            : .gpu(try ManifestReader.peekFamily(directoryURL: directory))
        let choice = try ReasoningFallback.choice(for: kind, requested: reasoningLevel)
        ServerLog.residency(
            "reasoning=\(choice.effective.rawValue)"
                + (choice.effective == reasoningLevel
                    ? "" : " (server level \(reasoningLevel.rawValue))"))
        return (choice.thinking, choice.effort)
    }
}
