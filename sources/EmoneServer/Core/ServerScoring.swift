import Emone
import Foundation

/// `POST /v1/x/score`: the exact log-probability of fixed candidate
/// continuations after a raw-text context, with no chat template.
///
/// Built for fill-in-the-blank measurement (which word does the model expect
/// after this text?), where the candidates that matter can sit far below any
/// top-k list. Each number is read from the full logits row (`CandidateScore`),
/// so it is exact rather than a bound; a multi-token candidate is the chain
/// rule over its own tokens.
public struct ScoreRequest: Decodable, Sendable {
    public let model: String
    /// Raw text, tokenized as is: no template, no special tokens.
    public let prompt: String
    /// The continuations to score, each directly after `prompt`; spell any
    /// leading space ("` He`").
    public let candidates: [String]

    public init(model: String, prompt: String, candidates: [String]) {
        self.model = model
        self.prompt = prompt
        self.candidates = candidates
    }

    /// The most candidates one request may carry.
    public static let maximumCandidates = 256

    func validated() throws -> ScoreRequest {
        func invalid(_ message: String, _ param: String) -> ServerRequestError {
            .invalid(message: message, param: param, code: "invalid_value")
        }
        guard !prompt.isEmpty else { throw invalid("prompt must not be empty", "prompt") }
        guard !candidates.isEmpty, candidates.count <= Self.maximumCandidates else {
            throw invalid(
                "candidates must hold 1 to \(Self.maximumCandidates) strings", "candidates")
        }
        guard candidates.allSatisfy({ !$0.isEmpty }) else {
            throw invalid("a candidate must not be empty", "candidates")
        }
        return self
    }
}

public struct ScoredCandidate: Equatable, Sendable {
    public let text: String
    public let tokens: [Int32]
    /// Each token's text, decoded alone.
    public let tokenTexts: [String]
    /// Natural-log probability of each token given the prompt and the
    /// candidate's earlier tokens.
    public let tokenLogprobs: [Double]
    /// True when the prompt and the candidate tokenize as a whole to the
    /// prompt's own tokens followed by these; false when a BPE merge crossed
    /// the boundary, so the candidate was tokenized on its own instead.
    public let boundaryClean: Bool

    public var logprob: Double { tokenLogprobs.reduce(0, +) }

    func jsonObject() -> [String: Any] {
        [
            "text": text,
            "logprob": logprob,
            "tokens": tokens.map(Int.init),
            "token_strings": tokenTexts,
            "token_logprobs": tokenLogprobs,
            "boundary_clean": boundaryClean,
        ]
    }
}

public struct ScoreResult: Equatable, Sendable {
    public let model: String
    public let promptTokens: Int
    public let candidates: [ScoredCandidate]

    func jsonObject() -> [String: Any] {
        [
            "object": "score",
            "model": model,
            "prompt_tokens": promptTokens,
            "candidates": candidates.map { $0.jsonObject() },
        ]
    }

    /// Splits each `prompt + candidate` tokenization into the prompt's tokens
    /// and the candidate's, falling back to tokenizing the candidate alone
    /// when the joint tokenization does not begin with the prompt's.
    static func candidateTokens(
        prompt: [Int32], candidates: [String], promptText: String,
        encode: (String) -> [Int32]
    ) -> [(tokens: [Int32], clean: Bool)] {
        candidates.map { candidate in
            let joint = encode(promptText + candidate)
            if joint.count > prompt.count, Array(joint.prefix(prompt.count)) == prompt {
                return (Array(joint.dropFirst(prompt.count)), true)
            }
            return (encode(candidate), false)
        }
    }
}

/// A backend that can score candidates. Kept apart from
/// `ServerInferenceBackend`, as `PromptTokenCounting` is, so engines and test
/// doubles without it answer 501 rather than pretending.
public protocol ContinuationScoring: Sendable {
    func score(_ request: ScoreRequest) async throws -> ScoreResult
}
