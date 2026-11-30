import Emone
import Foundation
import Synchronization

/// What `GET /v1/status` answers: enough for a status display (the menu bar
/// item in `sources/EmoneMenuBar`) to show that the server is up, whether it is
/// generating, and how fast and how large it is, without sending a request
/// that touches the model.
public struct ServerStatusReport: Sendable, Codable, Equatable {
    public var status: String
    public var model: String
    /// `idle`, `prefill` or `decode`, as `GET /v1/prefill-progress` reports it.
    public var phase: PrefillProgress.Phase
    /// Decode speed of the current generation, or of the last one once it has
    /// finished; `nil` until a generation has produced two tokens.
    public var tokensPerSecond: Double?
    /// This process's `phys_footprint`, in bytes; `nil` when `task_info` refuses.
    public var memoryBytes: Int?

    enum CodingKeys: String, CodingKey {
        case status, model, phase
        case tokensPerSecond = "tokens_per_second"
        case memoryBytes = "memory_bytes"
    }

    public init(
        status: String, model: String, phase: PrefillProgress.Phase,
        tokensPerSecond: Double?, memoryBytes: Int?
    ) {
        self.status = status
        self.model = model
        self.phase = phase
        self.tokensPerSecond = tokensPerSecond
        self.memoryBytes = memoryBytes
    }

    /// The report for this process right now.
    static func current(model: String) -> ServerStatusReport {
        let footprint = ProcessMemory.physFootprintMiB()
        return ServerStatusReport(
            status: "ok", model: model,
            phase: PrefillProgressMonitor.snapshot.phase,
            tokensPerSecond: DecodeRateMonitor.tokensPerSecond(),
            memoryBytes: footprint < 0 ? nil : Int(footprint * 1_048_576))
    }
}

/// Decode speed of the most recently started generation, measured from its
/// first token to its latest. It follows the generation numbers that
/// `PrefillProgressMonitor` hands out: a token from an older generation is
/// ignored, a token from a newer one starts a fresh measurement, and the rate
/// of a finished generation is kept so an idle display can still show it.
enum DecodeRateMonitor {
    struct State {
        var generation = -1
        var firstToken: ContinuousClock.Instant?
        var lastToken: ContinuousClock.Instant?
        var tokens = 0
    }

    static let shared = Mutex(State())

    static func token(generation: Int, at now: ContinuousClock.Instant = .now) {
        shared.withLock {
            if generation > $0.generation {
                $0 = State(generation: generation, firstToken: now, lastToken: now, tokens: 1)
            } else if generation == $0.generation {
                $0.lastToken = now
                $0.tokens += 1
            }
        }
    }

    /// Forget every measurement. Tests only: the monitor is process-wide.
    static func reset() {
        shared.withLock { $0 = State() }
    }

    static func tokensPerSecond() -> Double? {
        shared.withLock { Self.rate(of: $0) }
    }

    static func rate(of state: State) -> Double? {
        guard state.tokens >= 2, let first = state.firstToken, let last = state.lastToken
        else { return nil }
        let elapsed = last - first
        let seconds =
            Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18
        guard seconds > 0 else { return nil }
        return Double(state.tokens - 1) / seconds
    }
}
