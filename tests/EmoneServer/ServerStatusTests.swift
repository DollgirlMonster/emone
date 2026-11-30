import Foundation
import Testing

@testable import EmoneServerCore

/// `DecodeRateMonitor` is process-wide, so these run one at a time.
@Suite("Server status", .serialized)
struct ServerStatusTests {
    @Test func theRateIsTokensAfterTheFirstOverElapsedTime() throws {
        DecodeRateMonitor.reset()
        defer { DecodeRateMonitor.reset() }
        let start = ContinuousClock.now
        let generation = 5
        DecodeRateMonitor.token(generation: generation, at: start)
        #expect(DecodeRateMonitor.tokensPerSecond() == nil, "one token has no rate")
        for step in 1...10 {
            DecodeRateMonitor.token(generation: generation, at: start + .milliseconds(100 * step))
        }
        // 10 tokens after the first, over one second.
        let rate = try #require(DecodeRateMonitor.tokensPerSecond())
        #expect(abs(rate - 10) < 1e-9)

        // An older generation's token is ignored; the rate survives the end of
        // its generation so an idle display can still show it.
        DecodeRateMonitor.token(generation: generation - 1, at: start + .seconds(30))
        #expect(abs((DecodeRateMonitor.tokensPerSecond() ?? 0) - 10) < 1e-9)

        // A newer generation starts a fresh measurement.
        DecodeRateMonitor.token(generation: generation + 1, at: start + .seconds(40))
        #expect(DecodeRateMonitor.tokensPerSecond() == nil)
    }

    @Test func theReportEncodesWithSnakeCaseKeys() throws {
        let report = ServerStatusReport(
            status: "ok", model: "m", phase: .decode, tokensPerSecond: 41.5,
            memoryBytes: 1024)
        let object = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(report))
                as? [String: Any])
        #expect(object["tokens_per_second"] as? Double == 41.5)
        #expect(object["memory_bytes"] as? Int == 1024)
        #expect(object["phase"] as? String == "decode")
        #expect(object["model"] as? String == "m")
    }
}
