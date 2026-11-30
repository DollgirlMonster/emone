/// The server port the menu bar item watches: `--port <n>`, else `EMONE_PORT`,
/// else 8089, the port `tools/serve.sh` serves on by default. The host is
/// always 127.0.0.1.
public enum MenuBarArguments {
    public static let defaultPort = 8089

    public static func port(arguments: [String], environment: [String: String]) -> Int {
        if let flag = arguments.firstIndex(of: "--port"), flag + 1 < arguments.count,
            let port = valid(arguments[flag + 1])
        {
            return port
        }
        if let value = environment["EMONE_PORT"], let port = valid(value) {
            return port
        }
        return defaultPort
    }

    private static func valid(_ text: String) -> Int? {
        guard let port = Int(text), (1...65_535).contains(port) else { return nil }
        return port
    }
}
