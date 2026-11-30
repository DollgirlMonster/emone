import Foundation

/// What the status item shows, read from the server's own monitors in the
/// same process.
public struct ServerActivity: Equatable, Sendable {
    public var model: String
    /// True while a request is in prefill or decode.
    public var generating: Bool
    public var tokensPerSecond: Double?
    public var memoryBytes: Int?

    public init(model: String, generating: Bool, tokensPerSecond: Double?, memoryBytes: Int?) {
        self.model = model
        self.generating = generating
        self.tokensPerSecond = tokensPerSecond
        self.memoryBytes = memoryBytes
    }

    /// The optional readout beside the icon: "41.8 tok/s · 22.4 GB". Either
    /// half is left out until the server has a value for it.
    public var readout: String {
        var parts: [String] = []
        if let rate = tokensPerSecond {
            parts.append(String(format: "%.1f tok/s", rate))
        }
        if let bytes = memoryBytes {
            parts.append(String(format: "%.1f GB", Double(bytes) / 1_000_000_000))
        }
        return parts.joined(separator: " · ")
    }
}
