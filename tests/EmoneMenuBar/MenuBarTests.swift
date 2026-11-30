import AppKit
import Foundation
import Testing

@testable import EmoneMenuBar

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
        // The first preview's bug was a picker stuck on one node; 3 x 4 x 2 = 24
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

@Suite("Menu bar readout")
struct ServerActivityTests {
    @Test func bothNumbersWhenTheServerHasThem() {
        let activity = ServerActivity(
            model: "qwen36", generating: true, tokensPerSecond: 41.8,
            memoryBytes: 22_400_000_000)
        #expect(activity.readout == "41.8 tok/s · 22.4 GB")
    }

    @Test func onlyMemoryBeforeTheFirstGeneration() {
        let activity = ServerActivity(
            model: "m", generating: false, tokensPerSecond: nil, memoryBytes: 1_500_000_000)
        #expect(activity.readout == "1.5 GB")
    }

    @Test func nothingWhenNeitherIsKnown() {
        let activity = ServerActivity(
            model: "m", generating: false, tokensPerSecond: nil, memoryBytes: nil)
        #expect(activity.readout.isEmpty)
    }
}
