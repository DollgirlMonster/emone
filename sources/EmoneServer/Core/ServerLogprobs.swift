import Emone
import Foundation

/// One generated token's logprob entry as the OpenAI APIs spell it: the
/// token's text, its raw bytes (a byte-level piece can be part of a UTF-8
/// scalar, so the text alone can be lossy), its log-probability, and the most
/// likely alternatives at its position. See `TokenLogprob` for which
/// distribution the numbers come from.
public struct ServerTokenLogprob: Equatable, Sendable {
    public struct Entry: Equatable, Sendable {
        public let token: String
        public let bytes: [UInt8]
        public let logprob: Float

        public init(token: String, bytes: [UInt8], logprob: Float) {
            self.token = token
            self.bytes = bytes
            self.logprob = logprob
        }

        /// The id's own bytes, decoded lossily for the text.
        init(id: Int32, logprob: Float, tokenizer: GFTokenizer) {
            let bytes = GFDetokenizer.bytes(of: id, tokenizer: tokenizer) ?? []
            self.init(
                token: String(decoding: bytes, as: UTF8.self), bytes: bytes,
                logprob: logprob)
        }

        /// The Chat Completions shape; `logprob` is clamped to a finite
        /// value, because JSON has no -infinity (OpenAI uses -9999.0).
        func jsonObject() -> [String: Any] {
            [
                "token": token,
                "logprob": Double(logprob.isFinite ? logprob : -9999),
                "bytes": bytes.map(Int.init),
            ]
        }
    }

    public let chosen: Entry
    public let top: [Entry]

    public init(chosen: Entry, top: [Entry]) {
        self.chosen = chosen
        self.top = top
    }

    init(_ logprob: TokenLogprob, tokenizer: GFTokenizer) {
        self.init(
            chosen: Entry(id: logprob.id, logprob: logprob.logprob, tokenizer: tokenizer),
            top: logprob.top.map {
                Entry(id: $0.id, logprob: $0.logprob, tokenizer: tokenizer)
            })
    }

    /// One `choices[].logprobs.content[]` item (Chat Completions), which is
    /// also the Responses API's `output_text.logprobs[]` item.
    public func jsonObject() -> [String: Any] {
        var object = chosen.jsonObject()
        object["top_logprobs"] = top.map { $0.jsonObject() }
        return object
    }
}
