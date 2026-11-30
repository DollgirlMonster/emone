import AppKit
import EmoneMenuBarCore
import Foundation

// emone's menu bar status item. It only reads the loopback server's
// `GET /v1/status`; it never starts, stops or configures the server, and the
// server never depends on it.
let port = MenuBarArguments.port(
    arguments: CommandLine.arguments, environment: ProcessInfo.processInfo.environment)
let application = NSApplication.shared
application.setActivationPolicy(.accessory)
let controller = MenuBarController(port: port)
controller.start()
application.run()
