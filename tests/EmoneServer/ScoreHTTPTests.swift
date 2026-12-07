import Foundation
import NIOCore
import Testing

@testable import Emone
@testable import EmoneServerCore

@Suite("Score endpoint")
struct ScoreHTTPTests {
    private final class Seen: @unchecked Sendable {
        private let lock = NSLock()
        private var requests: [ScoreRequest] = []
        var last: ScoreRequest? { lock.withLock { requests.last } }
        func record(_ request: ScoreRequest) { lock.withLock { requests.append(request) } }
    }

    private actor ScoringBackend: ServerInferenceBackend, ContinuationScoring {
        let seen = Seen()

        func generate(
            _ request: ValidatedChatRequest,
            onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
        ) async throws -> ServerCompletion {
            ServerCompletion(
                content: "", toolCalls: [], finishReason: "stop",
                usage: OpenAIUsage(promptTokens: 0, completionTokens: 0, totalTokens: 0))
        }

        func score(_ request: ScoreRequest) async throws -> ScoreResult {
            seen.record(request)
            return ScoreResult(
                model: request.model, promptTokens: 9,
                candidates: request.candidates.map {
                    ScoredCandidate(
                        text: $0, tokens: [11, 12], tokenTexts: [" F", "ae"],
                        tokenLogprobs: [-3, -8.5], boundaryClean: true)
                })
        }
    }

    private actor PlainBackend: ServerInferenceBackend {
        func generate(
            _ request: ValidatedChatRequest,
            onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
        ) async throws -> ServerCompletion {
            ServerCompletion(
                content: "", toolCalls: [], finishReason: "stop",
                usage: OpenAIUsage(promptTokens: 0, completionTokens: 0, totalTokens: 0))
        }
    }

    private static func withServer<T>(
        _ backend: any ServerInferenceBackend, _ body: (Int) async throws -> T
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

    private static func post(_ port: Int, _ json: String) async throws -> ([String: Any], Int) {
        var request = URLRequest(url: try localURL(port: port, "/v1/x/score"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(json.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        return (object, try #require(response as? HTTPURLResponse).statusCode)
    }

    @Test("A score request reaches the backend and comes back in full")
    func scores() async throws {
        let backend = ScoringBackend()
        try await Self.withServer(backend) { port in
            let (object, status) = try await Self.post(
                port,
                #"{"model":"test-model","prompt":"Casey went home.","candidates":[" He"," Fae"]}"#)
            #expect(status == 200)
            #expect(backend.seen.last?.prompt == "Casey went home.")
            #expect(backend.seen.last?.candidates == [" He", " Fae"])
            #expect(object["object"] as? String == "score")
            #expect(object["prompt_tokens"] as? Int == 9)
            let candidates = try #require(object["candidates"] as? [[String: Any]])
            #expect(candidates.map { $0["text"] as? String } == [" He", " Fae"])
            #expect(candidates[1]["logprob"] as? Double == -11.5)
            #expect(candidates[1]["token_logprobs"] as? [Double] == [-3, -8.5])
            #expect(candidates[1]["token_strings"] as? [String] == [" F", "ae"])
            #expect(candidates[1]["tokens"] as? [Int] == [11, 12])
            #expect(candidates[1]["boundary_clean"] as? Bool == true)
        }
    }

    @Test("Bad requests are refused before the backend sees them")
    func refusals() async throws {
        let backend = ScoringBackend()
        try await Self.withServer(backend) { port in
            for (body, expected) in [
                (#"{"model":"test-model","prompt":"","candidates":[" a"]}"#, 400),
                (#"{"model":"test-model","prompt":"x","candidates":[]}"#, 400),
                (#"{"model":"test-model","prompt":"x","candidates":[""]}"#, 400),
                (#"{"model":"test-model","prompt":"x"}"#, 400),
                (#"{"model":"other","prompt":"x","candidates":[" a"]}"#, 404),
            ] {
                let (_, status) = try await Self.post(port, body)
                #expect(status == expected, "\(body)")
            }
            #expect(backend.seen.last == nil)
        }
    }

    @Test("A backend that cannot score answers 501")
    func unsupported() async throws {
        try await Self.withServer(PlainBackend()) { port in
            let (_, status) = try await Self.post(
                port, #"{"model":"test-model","prompt":"x","candidates":[" a"]}"#)
            #expect(status == 501)
        }
    }

    @Test("A candidate takes its tokens from the joint tokenization when the boundary is clean")
    func boundary() {
        // A toy tokenizer: one id per character, except "ab" merges.
        func encode(_ text: String) -> [Int32] {
            var ids: [Int32] = []
            var chars = Array(text)
            while !chars.isEmpty {
                if chars.count >= 2, chars[0] == "a", chars[1] == "b" {
                    ids.append(99)
                    chars.removeFirst(2)
                } else {
                    ids.append(Int32(chars.removeFirst().asciiValue ?? 0))
                }
            }
            return ids
        }
        let prompt = encode("xa")
        let split = ScoreResult.candidateTokens(
            prompt: prompt, candidates: ["c", "b"], promptText: "xa", encode: encode)
        #expect(split[0].tokens == [Int32(Character("c").asciiValue!)])
        #expect(split[0].clean)
        // "xa" + "b" merges across the boundary: tokenized alone instead.
        #expect(split[1].tokens == [Int32(Character("b").asciiValue!)])
        #expect(!split[1].clean)
    }
}
