import AppKit
import CoreGraphics
import Foundation

/// emone's menu bar status item, hosted inside the server process.
///
/// It reads the server's state through `activity` (in-process, no HTTP),
/// lights a new random path through the network icon on every step while the
/// server generates, lights nothing while it does not, and can show decode speed
/// and memory beside the icon. Quit asks the server to shut down the way
/// Ctrl-C does. It never touches the model.
@MainActor
public final class StatusItem: NSObject {
    static let refreshInterval = Duration.milliseconds(500)
    static let stepInterval = Duration.milliseconds(285)
    static let readoutKey = "EmoneMenuBarShowsReadout"

    private let item: NSStatusItem
    private let activity: @MainActor () -> ServerActivity
    private let onQuit: @MainActor () -> Void
    private var current: ServerActivity
    /// The lit path; `nil` while the server is not generating.
    private var path: NetworkIcon.Path?
    private var generator = SystemRandomNumberGenerator()
    private let headerItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let readoutItem = NSMenuItem(
        title: "Show tok/s and memory", action: #selector(StatusItem.toggleReadout),
        keyEquivalent: "")

    private var showsReadout: Bool {
        get { UserDefaults.standard.bool(forKey: Self.readoutKey) }
        set { UserDefaults.standard.set(newValue, forKey: Self.readoutKey) }
    }

    /// True when this process can show a status item: it runs inside a
    /// logged-in desktop session. Over SSH, or under launchd with no one logged
    /// in, there is no window server to talk to and the server stays headless.
    public nonisolated static var desktopSessionAvailable: Bool {
        CGSessionCopyCurrentDictionary() != nil
    }

    public init(
        activity: @escaping @MainActor () -> ServerActivity,
        onQuit: @escaping @MainActor () -> Void
    ) {
        // A status item needs the shared application; `.accessory` keeps the
        // server out of the Dock and the app switcher.
        NSApplication.shared.setActivationPolicy(.accessory)
        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.activity = activity
        self.onQuit = onQuit
        current = activity()
        super.init()
        let menu = NSMenu()
        headerItem.isEnabled = false
        menu.addItem(headerItem)
        menu.addItem(.separator())
        readoutItem.target = self
        menu.addItem(readoutItem)
        menu.addItem(.separator())
        let quitItem = NSMenuItem(
            title: "Quit emone", action: #selector(StatusItem.quit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
        item.menu = menu
        render()
        start()
    }

    /// Run-loop timers, not tasks: the server's top-level code is itself a
    /// main-actor job that blocks inside `NSApplication.run()`, so main-actor
    /// tasks queued behind it never start. Timers fire from the run loop.
    private func start() {
        let refresh = Timer(timeInterval: Self.seconds(Self.refreshInterval), repeats: true) {
            [weak self] _ in MainActor.assumeIsolated { self?.refresh() }
        }
        let step = Timer(timeInterval: Self.seconds(Self.stepInterval), repeats: true) {
            [weak self] _ in MainActor.assumeIsolated { self?.step() }
        }
        // `.common` so they keep firing while the menu is open.
        RunLoop.main.add(refresh, forMode: .common)
        RunLoop.main.add(step, forMode: .common)
    }

    static func seconds(_ duration: Duration) -> TimeInterval {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    private func refresh() {
        let next = activity()
        guard next != current else { return }
        current = next
        if current.generating, path == nil {
            path = NetworkIcon.randomPath(after: nil, using: &generator)
        } else if !current.generating {
            path = nil
        }
        render()
    }

    private func step() {
        guard current.generating else { return }
        path = NetworkIcon.randomPath(after: path, using: &generator)
        render()
    }

    private func render() {
        guard let button = item.button else { return }
        button.image = NetworkIcon.image(lit: path)
        button.imagePosition = .imageLeading
        button.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        let readout = showsReadout ? current.readout : ""
        button.title = readout.isEmpty ? "" : " " + readout
        readoutItem.state = showsReadout ? .on : .off
        let state = current.generating ? "generating" : "running"
        headerItem.title =
            current.model.isEmpty ? "emone: \(state)" : "emone: \(state), \(current.model)"
    }

    @objc private func toggleReadout() {
        showsReadout.toggle()
        render()
    }

    @objc private func quit() {
        onQuit()
    }

    /// Runs AppKit's event loop on the main thread, which the status item needs
    /// for its menu, until `until` returns. The wait runs off the main actor,
    /// because the caller's main-actor job is the one blocked in the loop; the
    /// stop is handed to the run loop directly for the same reason.
    public static func runEventLoop(until wait: @escaping @Sendable () async -> Void) {
        Task.detached {
            await wait()
            let main = CFRunLoopGetMain()
            CFRunLoopPerformBlock(main, CFRunLoopMode.commonModes.rawValue) {
                MainActor.assumeIsolated { stopEventLoop() }
            }
            CFRunLoopWakeUp(main)
        }
        NSApplication.shared.run()
    }

    private static func stopEventLoop() {
        let application = NSApplication.shared
        application.stop(nil)
        // `stop` takes effect after the next event; post one so the loop
        // returns now rather than on the next mouse move.
        if let wake = NSEvent.otherEvent(
            with: .applicationDefined, location: .zero, modifierFlags: [],
            timestamp: 0, windowNumber: 0, context: nil, subtype: 0, data1: 0, data2: 0)
        {
            application.postEvent(wake, atStart: true)
        }
    }
}
