import Foundation

/// What the menu bar item knows about the server at one poll.
public enum StatusReading: Equatable, Sendable {
    /// Nothing answers on the port.
    case stopped
    /// The server is up. `generating` is true while a request is in prefill or
    /// decode.
    case running(Details)

    public struct Details: Equatable, Sendable {
        public var model: String
        public var generating: Bool
        public var tokensPerSecond: Double?
        public var memoryBytes: Int?

        public init(
            model: String, generating: Bool, tokensPerSecond: Double?, memoryBytes: Int?
        ) {
            self.model = model
            self.generating = generating
            self.tokensPerSecond = tokensPerSecond
            self.memoryBytes = memoryBytes
        }
    }

    /// Decodes a `GET /v1/status` body. Mirrors the server's
    /// `ServerStatusReport` rather than importing it, so this target does not
    /// link the engine.
    public static func decode(statusBody data: Data) -> StatusReading? {
        struct Body: Decodable {
            var model: String
            var phase: String
            var tokensPerSecond: Double?
            var memoryBytes: Int?

            enum CodingKeys: String, CodingKey {
                case model, phase
                case tokensPerSecond = "tokens_per_second"
                case memoryBytes = "memory_bytes"
            }
        }
        guard let body = try? JSONDecoder().decode(Body.self, from: data) else { return nil }
        return .running(
            Details(
                model: body.model, generating: body.phase != "idle",
                tokensPerSecond: body.tokensPerSecond, memoryBytes: body.memoryBytes))
    }

    /// The optional readout beside the icon: "41.8 tok/s · 22.4 GB". Either
    /// half is left out when the server has not reported it yet; stopped shows
    /// nothing.
    public var readout: String {
        guard case .running(let details) = self else { return "" }
        var parts: [String] = []
        if let rate = details.tokensPerSecond {
            parts.append(String(format: "%.1f tok/s", rate))
        }
        if let bytes = details.memoryBytes {
            parts.append(String(format: "%.1f GB", Double(bytes) / 1_000_000_000))
        }
        return parts.joined(separator: " · ")
    }
}

/// Polls the loopback server. Only ever talks to 127.0.0.1.
public struct StatusClient: Sendable {
    public let port: Int

    public init(port: Int) {
        self.port = port
    }

    public func read() async -> StatusReading {
        let session = URLSession(configuration: .ephemeral)
        defer { session.finishTasksAndInvalidate() }
        if let data = await fetch("/v1/status", session: session),
            let reading = StatusReading.decode(statusBody: data)
        {
            return reading
        }
        // A server built before `/v1/status` still answers `/health`.
        if await fetch("/health", session: session) != nil {
            return .running(
                .init(model: "", generating: false, tokensPerSecond: nil, memoryBytes: nil))
        }
        return .stopped
    }

    private func fetch(_ path: String, session: URLSession) async -> Data? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return nil }
        var request = URLRequest(url: url)
        request.timeoutInterval = 1
        guard let reply = try? await session.data(for: request),
            (reply.1 as? HTTPURLResponse)?.statusCode == 200
        else { return nil }
        return reply.0
    }
}
