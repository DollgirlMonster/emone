import Foundation
import NIOCore
import Testing

@testable import Emone
@testable import EmoneServerCore

/// Logprobs over HTTP: what each API asks for reaches the generation config,
/// and the entries come back in each API's shape -- whole on a plain response,
/// spread across chunks on a stream, with nothing added to a request that did
/// not ask.
@Suite("Logprobs over HTTP")
struct LogprobsHTTPTests {
    private final class Seen: @unchecked Sendable {
        private let lock = NSLock()
        private var configs: [GenerationConfig] = []
        var last: GenerationConfig? { lock.withLock { configs.last } }
        func record(_ config: GenerationConfig) { lock.withLock { configs.append(config) } }
    }

    private static let entries = [
        ServerTokenLogprob(
            chosen: .init(token: "hel", bytes: Array("hel".utf8), logprob: -0.25),
            top: [
                .init(token: "hel", bytes: Array("hel".utf8), logprob: -0.25),
                .init(token: "he", bytes: Array("he".utf8), logprob: -1.5),
            ]),
        ServerTokenLogprob(
            chosen: .init(token: "lo", bytes: Array("lo".utf8), logprob: -.infinity),
            top: []),
    ]

    /// Two tokens, each logprob ahead of its text, as the engine emits them.
    private actor Backend: ServerInferenceBackend {
        let seen = Seen()

        func generate(
            _ request: ValidatedChatRequest,
            onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
        ) async throws -> ServerCompletion {
            seen.record(request.generationConfig)
            let asked = request.generationConfig.logprobs != nil
            if asked { onEvent(.logprob(LogprobsHTTPTests.entries[0])) }
            onEvent(.content("hel"))
            if asked { onEvent(.logprob(LogprobsHTTPTests.entries[1])) }
            onEvent(.content("lo"))
            return ServerCompletion(
                content: "hello", toolCalls: [], finishReason: "stop",
                usage: OpenAIUsage(promptTokens: 3, completionTokens: 2, totalTokens: 5),
                logprobs: asked ? LogprobsHTTPTests.entries : nil)
        }
    }

    private static func withServer<T>(
        _ backend: Backend, _ body: (Int) async throws -> T
    ) async throws -> T {
        let server = EmoneHTTPServer(modelID: "test-model", queueLimit: 2, backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        do {
            let result = try await body(port)
            try await server.shutdown()
            return result
        } catch {
            try await server.shutdown()
            throw error
        }
    }

    private static func post(
        _ port: Int, _ path: String, _ json: String
    ) async throws -> (Data, Int) {
        var request = URLRequest(url: try localURL(port: port, path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(json.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        return (data, try #require(response as? HTTPURLResponse).statusCode)
    }

    private static func object(_ data: Data) throws -> [String: Any] {
        try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private static func dataLines(_ data: Data) throws -> [[String: Any]] {
        try String(decoding: data, as: UTF8.self).components(separatedBy: "\n\n")
            .compactMap { block in
                guard
                    let line = block.split(separator: "\n").first(where: { $0.hasPrefix("data: ") })
                else { return nil }
                let payload = line.dropFirst(6)
                guard payload != "[DONE]" else { return nil }
                return try #require(
                    JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any])
            }
    }

    private static let chat = #""model":"test-model","messages":[{"role":"user","content":"hi"}]"#

    @Test("A chat request with logprobs gets every entry, with its alternatives")
    func chatNonStreaming() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            let (data, status) = try await Self.post(
                port, "/v1/chat/completions", "{\(Self.chat),\"logprobs\":true,\"top_logprobs\":2}")
            #expect(status == 200)
            #expect(backend.seen.last?.logprobs == 2)
            let choices = try #require(try Self.object(data)["choices"] as? [[String: Any]])
            let logprobs = try #require(choices[0]["logprobs"] as? [String: Any])
            #expect(logprobs["refusal"] is NSNull)
            let content = try #require(logprobs["content"] as? [[String: Any]])
            #expect(content.map { $0["token"] as? String } == ["hel", "lo"])
            #expect(content[0]["logprob"] as? Double == -0.25)
            #expect(content[0]["bytes"] as? [Int] == [104, 101, 108])
            let top = try #require(content[0]["top_logprobs"] as? [[String: Any]])
            #expect(top.map { $0["token"] as? String } == ["hel", "he"])
            // JSON has no -infinity; OpenAI's stand-in is -9999.
            #expect(content[1]["logprob"] as? Double == -9999)
        }
    }

    @Test("A chat request without logprobs is answered exactly as before")
    func chatWithout() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            let (data, status) = try await Self.post(
                port, "/v1/chat/completions", "{\(Self.chat)}")
            #expect(status == 200)
            #expect(backend.seen.last?.logprobs == nil)
            let choices = try #require(try Self.object(data)["choices"] as? [[String: Any]])
            #expect(choices[0]["logprobs"] == nil)
        }
    }

    @Test("A stream's chunks carry the entries in order, ahead of nothing they belong to")
    func chatStreaming() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            let (data, status) = try await Self.post(
                port, "/v1/chat/completions",
                "{\(Self.chat),\"stream\":true,\"logprobs\":true}")
            #expect(status == 200)
            #expect(backend.seen.last?.logprobs == 0)
            let chunks = try Self.dataLines(data)
            var tokens: [String] = []
            for chunk in chunks {
                let choice = (chunk["choices"] as? [[String: Any]])?.first
                guard let logprobs = choice?["logprobs"] as? [String: Any] else { continue }
                let content = try #require(logprobs["content"] as? [[String: Any]])
                let delta = choice?["delta"] as? [String: Any]
                // An entry rides the chunk with its own text.
                #expect(content.map { $0["token"] as? String } == [delta?["content"] as? String])
                tokens += content.compactMap { $0["token"] as? String }
            }
            #expect(tokens == ["hel", "lo"])
        }
    }

    @Test("top_logprobs is refused without logprobs, and past 20")
    func chatValidation() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            for body in [
                "{\(Self.chat),\"top_logprobs\":3}",
                "{\(Self.chat),\"logprobs\":true,\"top_logprobs\":21}",
                "{\(Self.chat),\"logprobs\":true,\"top_logprobs\":-1}",
            ] {
                let (data, status) = try await Self.post(port, "/v1/chat/completions", body)
                #expect(status == 400, "\(body)")
                let error = try #require(try Self.object(data)["error"] as? [String: Any])
                #expect(error["param"] as? String == "top_logprobs")
            }
            // logprobs: false with top_logprobs 0 is just a plain request.
            let (_, status) = try await Self.post(
                port, "/v1/chat/completions",
                "{\(Self.chat),\"logprobs\":false,\"top_logprobs\":0}")
            #expect(status == 200)
            #expect(backend.seen.last?.logprobs == nil)
        }
    }

    @Test("The Responses API returns them when included, and only then")
    func responses() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            let (data, status) = try await Self.post(
                port, "/v1/responses",
                """
                {"model":"test-model","input":"hi","top_logprobs":1,
                 "include":["message.output_text.logprobs"]}
                """)
            #expect(status == 200)
            #expect(backend.seen.last?.logprobs == 1)
            let output = try #require(try Self.object(data)["output"] as? [[String: Any]])
            let part = try #require((output[0]["content"] as? [[String: Any]])?.first)
            let logprobs = try #require(part["logprobs"] as? [[String: Any]])
            #expect(logprobs.map { $0["token"] as? String } == ["hel", "lo"])

            let (plain, plainStatus) = try await Self.post(
                port, "/v1/responses", #"{"model":"test-model","input":"hi","top_logprobs":3}"#)
            #expect(plainStatus == 200)
            #expect(backend.seen.last?.logprobs == nil)
            let plainOutput = try #require(try Self.object(plain)["output"] as? [[String: Any]])
            let plainPart = try #require((plainOutput[0]["content"] as? [[String: Any]])?.first)
            #expect((plainPart["logprobs"] as? [Any])?.isEmpty == true)
        }
    }

    @Test("A Responses stream spreads them over its text deltas and repeats them at done")
    func responsesStreaming() async throws {
        let backend = Backend()
        try await Self.withServer(backend) { port in
            let (data, status) = try await Self.post(
                port, "/v1/responses",
                """
                {"model":"test-model","input":"hi","stream":true,
                 "include":["message.output_text.logprobs"]}
                """)
            #expect(status == 200)
            let events = try Self.dataLines(data)
            let deltas = events.filter { $0["type"] as? String == "response.output_text.delta" }
            let streamed = deltas.flatMap {
                ($0["logprobs"] as? [[String: Any]] ?? []).compactMap { $0["token"] as? String }
            }
            #expect(streamed == ["hel", "lo"])
            let done = try #require(
                events.first { $0["type"] as? String == "response.output_text.done" })
            #expect((done["logprobs"] as? [Any])?.count == 2)
        }
    }
}
