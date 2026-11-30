import AppKit
import EmoneMenuBarCore
import Foundation

/// The status item: polls the server once a second, lights a new random path
/// through the network icon on every animation step while it generates, and
/// optionally shows decode speed and memory beside the icon.
@MainActor
final class MenuBarController: NSObject {
    static let pollInterval = Duration.seconds(1)
    static let stepInterval = Duration.milliseconds(285)
    static let readoutKey = "showReadout"

    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let client: StatusClient
    private var reading = StatusReading.stopped
    private var path = NetworkIcon.Path.resting
    private var generator = SystemRandomNumberGenerator()
    private let headerItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let readoutItem = NSMenuItem(
        title: "Show tok/s and memory", action: #selector(MenuBarController.toggleReadout),
        keyEquivalent: "")

    private var showsReadout: Bool {
        get { UserDefaults.standard.bool(forKey: Self.readoutKey) }
        set { UserDefaults.standard.set(newValue, forKey: Self.readoutKey) }
    }

    init(port: Int) {
        client = StatusClient(port: port)
        super.init()
        let menu = NSMenu()
        headerItem.isEnabled = false
        menu.addItem(headerItem)
        menu.addItem(.separator())
        readoutItem.target = self
        menu.addItem(readoutItem)
        menu.addItem(.separator())
        let quitItem = NSMenuItem(
            title: "Quit emone Menu Bar", action: #selector(MenuBarController.quit),
            keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
        item.menu = menu
        render()
    }

    func start() {
        Task {
            while true {
                let next = await client.read()
                if next != reading {
                    reading = next
                    render()
                }
                try? await Task.sleep(for: Self.pollInterval)
            }
        }
        Task {
            while true {
                try? await Task.sleep(for: Self.stepInterval)
                if case .running(let details) = reading, details.generating {
                    path = NetworkIcon.randomPath(after: path, using: &generator)
                    render()
                }
            }
        }
    }

    private func render() {
        guard let button = item.button else { return }
        let running = reading != .stopped
        button.image = NetworkIcon.image(lit: running ? path : nil)
        button.imagePosition = .imageLeading
        button.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        let readout = showsReadout ? reading.readout : ""
        button.title = readout.isEmpty ? "" : " " + readout
        readoutItem.state = showsReadout ? .on : .off
        headerItem.title = header()
    }

    private func header() -> String {
        guard case .running(let details) = reading else {
            return "emone: stopped (port \(client.port))"
        }
        let state = details.generating ? "generating" : "running"
        return details.model.isEmpty
            ? "emone: \(state) (port \(client.port))"
            : "emone: \(state), \(details.model)"
    }

    @objc private func toggleReadout() {
        showsReadout.toggle()
        render()
    }

    @objc private func quit() {
        NSApplication.shared.terminate(nil)
    }
}
