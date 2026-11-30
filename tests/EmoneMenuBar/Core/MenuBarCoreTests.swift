import AppKit
import Foundation
import Testing

@testable import EmoneMenuBarCore

@Suite("Menu bar network icon")
struct NetworkIconTests {
    /// A fixed-seed generator, so a failure names the same paths every run.
    struct SplitMix: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    @Test func everyStepMovesEveryLayerAndStaysInBounds() {
        var generator = SplitMix(state: 7)
        var previous = NetworkIcon.Path.resting
        var seen: Set<[Int]> = []
        for _ in 0..<200 {
            let next = NetworkIcon.randomPath(after: previous, using: &generator)
            #expect(next.nodes.count == NetworkIcon.layers.count)
            for (index, node) in next.nodes.enumerated() {
                #expect(NetworkIcon.layers[index].ys.indices.contains(node))
                #expect(node != previous.nodes[index], "layer \(index) repeated")
            }
            seen.insert(next.nodes)
            previous = next
        }
        // The old preview's bug was a picker stuck on one node; 3 x 4 x 2 = 24
        // paths exist, and 200 steps must reach well beyond a handful.
        #expect(seen.count >= 12)
    }

    @Test func theRestingPathIsInsideTheNetwork() {
        for (index, node) in NetworkIcon.Path.resting.nodes.enumerated() {
            #expect(NetworkIcon.layers[index].ys.indices.contains(node))
        }
    }

    @Test func theImageIsAMenuBarSizedTemplate() {
        let running = NetworkIcon.image(lit: .resting)
        let stopped = NetworkIcon.image(lit: nil)
        #expect(running.isTemplate)
        #expect(stopped.isTemplate)
        #expect(running.size == NSSize(width: 18, height: 18))
        #expect(running.accessibilityDescription == "emone running")
        #expect(stopped.accessibilityDescription == "emone stopped")
    }
}

@Suite("Menu bar status reading")
struct StatusReadingTests {
    func json(_ object: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: object)
    }

    @Test func aGeneratingServerDecodesWithItsNumbers() throws {
        let body = try json([
            "status": "ok", "model": "qwen36", "phase": "decode",
            "tokens_per_second": 41.8, "memory_bytes": 22_400_000_000,
        ])
        let reading = try #require(StatusReading.decode(statusBody: body))
        #expect(
            reading
                == .running(
                    .init(
                        model: "qwen36", generating: true, tokensPerSecond: 41.8,
                        memoryBytes: 22_400_000_000)))
        #expect(reading.readout == "41.8 tok/s · 22.4 GB")
    }

    @Test func anIdleServerWithNoRateYetShowsOnlyMemory() throws {
        let body = try json([
            "status": "ok", "model": "m", "phase": "idle",
            "tokens_per_second": NSNull(), "memory_bytes": 1_500_000_000,
        ])
        let reading = try #require(StatusReading.decode(statusBody: body))
        guard case .running(let details) = reading else {
            Issue.record("expected running")
            return
        }
        #expect(!details.generating)
        #expect(reading.readout == "1.5 GB")
    }

    @Test func prefillCountsAsGenerating() throws {
        let body = try json(["status": "ok", "model": "m", "phase": "prefill"])
        guard case .running(let details) = try #require(StatusReading.decode(statusBody: body))
        else {
            Issue.record("expected running")
            return
        }
        #expect(details.generating)
    }

    @Test func aStoppedServerShowsNoReadoutAndJunkDoesNotDecode() {
        #expect(StatusReading.stopped.readout.isEmpty)
        #expect(StatusReading.decode(statusBody: Data("not json".utf8)) == nil)
    }
}

@Suite("Menu bar arguments")
struct MenuBarArgumentsTests {
    @Test func theFlagBeatsTheEnvironmentWhichBeatsTheDefault() {
        #expect(
            MenuBarArguments.port(
                arguments: ["x", "--port", "9000"], environment: ["EMONE_PORT": "9100"])
                == 9000)
        let fromEnvironment = MenuBarArguments.port(
            arguments: ["x"], environment: ["EMONE_PORT": "9100"])
        #expect(fromEnvironment == 9100)
        #expect(MenuBarArguments.port(arguments: ["x"], environment: [:]) == 8089)
    }

    @Test func anInvalidPortFallsThrough() {
        #expect(
            MenuBarArguments.port(arguments: ["x", "--port", "0"], environment: [:]) == 8089)
        #expect(
            MenuBarArguments.port(arguments: ["x", "--port"], environment: ["EMONE_PORT": "abc"])
                == 8089)
    }
}
