import AppKit
import Foundation

/// The menu bar icon: a three-layer network (3, 4 and 2 nodes) in two tones,
/// full ink and 40% ink. Running lights one path through it in full ink; while
/// the server generates, a new random path is lit on every step; stopped
/// leaves the whole network at 40%.
///
/// The image is a template image, so macOS tints it for light and dark menu
/// bars and keeps the two tones as alpha.
public enum NetworkIcon {
    /// Node centres per layer, in a 24 x 24 design grid.
    static let layers: [(x: Double, ys: [Double])] = [
        (3, [6, 12, 18]),
        (12, [3, 9, 15, 21]),
        (21, [8, 16]),
    ]

    /// One node per layer: the path lit through the network.
    public struct Path: Equatable, Sendable {
        public var nodes: [Int]

        public init(_ nodes: [Int]) {
            self.nodes = nodes
        }

        /// The path a running, idle server shows.
        public static let resting = Path([1, 2, 0])
    }

    /// A random path that shares no node with `previous`, so each step visibly
    /// moves. Every layer has at least two nodes, so one always exists.
    public static func randomPath(
        after previous: Path?, using generator: inout some RandomNumberGenerator
    ) -> Path {
        var nodes: [Int] = []
        for (index, layer) in layers.enumerated() {
            let choices = layer.ys.indices.filter { $0 != previous?.nodes[index] }
            nodes.append(choices.randomElement(using: &generator) ?? 0)
        }
        return Path(nodes)
    }

    /// The icon at menu bar size. `lit` is the path to light; `nil` draws the
    /// stopped state, everything at 40%.
    public static func image(lit: Path?, pointSize: Double = 18) -> NSImage {
        let size = NSSize(width: pointSize, height: pointSize)
        let image = NSImage(size: size, flipped: true) { _ in
            draw(lit: lit, scale: pointSize / 24)
            return true
        }
        image.isTemplate = true
        image.accessibilityDescription = lit == nil ? "emone stopped" : "emone running"
        return image
    }

    static let dim = 0.4

    private static func draw(lit: Path?, scale: Double) {
        func point(_ layer: Int, _ node: Int) -> NSPoint {
            NSPoint(x: layers[layer].x * scale, y: layers[layer].ys[node] * scale)
        }
        func isLit(_ layer: Int, _ node: Int) -> Bool {
            lit?.nodes[layer] == node
        }
        for layer in 0..<(layers.count - 1) {
            for from in layers[layer].ys.indices {
                for to in layers[layer + 1].ys.indices {
                    let hot = isLit(layer, from) && isLit(layer + 1, to)
                    let line = NSBezierPath()
                    line.move(to: point(layer, from))
                    line.line(to: point(layer + 1, to))
                    line.lineWidth = (hot ? 1.6 : 0.8) * scale
                    line.lineCapStyle = .round
                    NSColor.black.withAlphaComponent(hot ? 1 : dim).setStroke()
                    line.stroke()
                }
            }
        }
        for (layer, column) in layers.enumerated() {
            for node in column.ys.indices {
                let hot = isLit(layer, node)
                let radius = (hot ? 2.4 : 2.0) * scale
                let centre = point(layer, node)
                let dot = NSBezierPath(
                    ovalIn: NSRect(
                        x: centre.x - radius, y: centre.y - radius,
                        width: radius * 2, height: radius * 2))
                NSColor.black.withAlphaComponent(hot ? 1 : dim).setFill()
                dot.fill()
            }
        }
    }
}
