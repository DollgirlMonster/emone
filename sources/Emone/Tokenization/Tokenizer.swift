import Foundation
import Tokenizers

public enum GFTokenizerError: Error, CustomStringConvertible {
    case missingSpecialToken(String)
    case invalidChatTemplate(String)
    case missingToolTemplate
    case unsupportedForDialect(String)

    public var description: String {
        switch self {
        case .missingSpecialToken(let t): return "tokenizer missing required special token: \(t)"
        case .invalidChatTemplate(let detail): return "invalid chat messages: \(detail)"
        case .missingToolTemplate:
            return "installed tokenizer is missing chat_template.jinja; reinstall the model"
        case .unsupportedForDialect(let operation):
            return "operation is not supported for this tokenizer's chat dialect: \(operation)"
        }
    }
}

/// The binary reasoning switch exposed by compatible Qwen/Ornith chat
/// templates. Ornith 1.5 accepts `enable_thinking=true|false`; it does not
/// define low/medium/high effort levels or a thinking-token budget.
public enum ModelThinkingMode: String, Codable, CaseIterable, Sendable {
    case off
    case on

    public var isEnabled: Bool { self == .on }

    /// Backwards-compatible resolution for processes that still configure the
    /// runtime through `EMONE_THINKING_MODE`. Unknown values retain the
    /// historical safe default of off.
    public static func resolved(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ModelThinkingMode {
        switch environment["EMONE_THINKING_MODE"]?.lowercased() {
        case "1", "on", "true", "yes": return .on
        default: return .off
        }
    }
}

/// The reasoning-effort levels defined by chat templates that support them.
/// The Qwen3.8-Flash-Next template accepts `reasoning_effort` while thinking
/// is on and injects an effort-specific instruction into the system block
/// (`xhigh` is its default; `medium` is accepted but injects no text). The
/// set is closed: the template raises on any other value (`minimal`, `high`,
/// `max`), so there is nothing further to add here.
/// Ornith 1.5 and Qwen 3.6 templates define no effort levels, so those
/// families reject these values at the surface instead of faking them.
/// `ReasoningLevel` is the one-picker view over this and `ModelThinkingMode`.
public enum ModelReasoningEffort: String, Codable, CaseIterable, Sendable {
    case low
    case medium
    case xhigh

    /// Environment resolution mirroring `ModelThinkingMode.resolved`:
    /// `EMONE_REASONING_EFFORT` selects a level, and unset or unknown values
    /// keep the safe default of nil (the template's own default applies).
    public static func resolved(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ModelReasoningEffort? {
        guard let raw = environment["EMONE_REASONING_EFFORT"]?.lowercased() else {
            return nil
        }
        return ModelReasoningEffort(rawValue: raw)
    }
}

/// Tokenizer wrapper for the compatible Qwen3.5-MoE ChatML model family.
///
/// Loads tokenizer sidecars in a completed `.gturbo/tokenizer/` directory.
/// Exposes typed accessors for the IDs the generator actually needs (BOS / EOS /
/// pad / end-of-turn) and adapts encode/decode to Int32 to match the buffer
/// types kernels consume.
///
/// Emone owns the minimal chat framing because the upstream
/// `tokenizer_config.json` has no `chat_template`. Literal control-token text in
/// user content is accepted as a trusted-input research-runtime limitation.
/// unchecked-invariant: immutable after `load`. The stored token ids and the
/// underlying swift-transformers tokenizer are never mutated afterwards, so
/// concurrent encode/decode calls only read.
public struct GFTokenizer: @unchecked Sendable {
    /// Nominal BOS. This is `<|endoftext|>` (the config's unused
    /// `bos_token_id`); it is never prepended — see `encode(_:addBOS:)`.
    public let bosID: Int32
    public let eosID: Int32
    public let padID: Int32
    public let endOfTurnID: Int32
    public let toolCallStartID: Int32
    public let toolCallEndID: Int32
    public let toolResponseID: Int32
    public let toolResponseEndID: Int32
    /// Alias of the `<think>` / `</think>` markers.
    public let channelStartID: Int32
    public let channelEndID: Int32
    /// ChatML `<think>` / `</think>` special-token IDs.
    public let thinkStartID: Int32?
    public let thinkEndID: Int32?
    public let stopTokenIDs: Set<Int32>
    public let vocabSize: Int
    /// How many ids the tokenizer can actually turn back into text: its own
    /// vocabulary, which for Qwen (248,077) is smaller than the padded
    /// lm_head (`vocabSize`, 248,320). An id in that gap has no token, so the
    /// detokenizer refuses it; the sampler is kept below this count.
    public let decodableVocabSize: Int

    /// Tokens that stand for a control marker rather than for text: the ChatML
    /// turn and tool barriers, the channel markers, and every stop token.
    ///
    /// Anything that reads a token as *bytes* -- the JSON grammar's token table
    /// is the one caller -- must skip these. Their `convertIdToToken` text is
    /// the marker's spelling, not a byte string the model emitted, and a
    /// grammar that treated `<|im_end|>` as those nine characters would allow a
    /// marker inside a JSON string, where the streaming decoder would then
    /// swallow it as a barrier.
    public var nonByteTokenIDs: Set<Int32> {
        var ids: Set<Int32> = [
            bosID, eosID, padID, endOfTurnID,
            toolCallStartID, toolCallEndID, toolResponseID, toolResponseEndID,
            channelStartID, channelEndID,
        ]
        if let thinkStartID { ids.insert(thinkStartID) }
        if let thinkEndID { ids.insert(thinkEndID) }
        ids.formUnion(stopTokenIDs)
        return ids
    }
    public let thinkingMode: ModelThinkingMode
    /// Requested effort override for effort-aware templates; nil means the
    /// template's own default. Cleared when thinking is off because every
    /// supported template ignores effort without thinking.
    public let reasoningEffort: ModelReasoningEffort?
    /// The `reasoning_effort` the bundled template is actually given: the
    /// requested effort when the template accepts it, else nil, which selects
    /// the template's own default. One family can ship templates with
    /// different effort sets: Qwen3.8-Flash-Next accepts low, medium and xhigh,
    /// Qwen 4 (same family) accepts xhigh, high, low and off and raises on
    /// medium. Without this, a medium request on Qwen 4 failed every render
    /// that goes through the template (tool chats, the frontier anchor).
    public let renderedReasoningEffort: String?
    /// The instruction the bundled template injects at the head of the system
    /// block for the active thinking/effort context (Qwen3.8-style templates
    /// inject an effort sentence; binary templates inject nothing). Derived
    /// from the template so it owns the wording; the manual ChatML renderer
    /// mirrors it.
    private let effortSystemInstruction: String?

    /// Generation-prompt suffix appended after the last message: derived from
    /// the tokenizer's bundled `chat_template.jinja`
    /// (`add_generation_prompt` with thinking disabled) when available,
    /// falling back to the pinned constant otherwise (R6).
    private let generationSuffix: String

    /// The bundled template rewritten for the Swift Jinja parser
    /// (`ChatTemplateCompatibility`), when the file needed it; nil renders the
    /// file as loaded. Every render passes it, so a template the parser
    /// refuses as written is still the one that renders.
    private let chatTemplateOverride: String?

    /// Whether prompts render through the bundled template rather than the
    /// manual ChatML renderer below. Only a template that needed the parser
    /// rewrite can take it -- no render of such a template was ever checked
    /// against the manual renderer -- and only when a probe conversation shows
    /// the manual renderer does not reproduce it (Qwen4-35B-A3B, whose prompt
    /// shape is not the Qwen 3.x one the renderer mirrors). Every template the
    /// parser always read keeps the manual renderer, so those prompts, and the
    /// goldens and prefix caches built on them, do not move.
    public private(set) var rendersWithTemplate = false

    @usableFromInline
    let tokenizer: any Tokenizer
    let byteLevelDecoderConfiguration: GFByteLevelDecoderConfiguration

    public static func load(
        from folder: URL,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil
    ) async throws -> GFTokenizer {
        try await GFTokenizerLoadCoordinator.shared.load(
            .local(folder.standardizedFileURL.path, thinkingMode, reasoningEffort))
    }

    public static func load(
        forModelDirectory modelDirectory: URL,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) async throws -> GFTokenizer {
        guard
            let folder = tokenizerFolder(
                forModelDirectory: modelDirectory, environment: environment)
        else {
            throw GFTokenizerError.missingToolTemplate
        }
        return try await load(
            from: folder,
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort)
    }

    public static func tokenizerFolder(
        forModelDirectory modelDirectory: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> URL? {
        let sidecar = modelDirectory
            .standardizedFileURL
            .appendingPathComponent("tokenizer", isDirectory: true)
        if hasTokenizerJSON(in: sidecar, fileManager: fileManager) {
            return sidecar
        }

        guard let override = environment["TURBO_FIELDFARE_TOKENIZER_DIR"], !override.isEmpty else {
            return nil
        }
        let overrideURL = URL(fileURLWithPath: override).standardizedFileURL
        return hasTokenizerJSON(in: overrideURL, fileManager: fileManager) ? overrideURL : nil
    }

    /// The folder to hand to `load(from:)` for a model directory, in either
    /// shape this project ships: a safetensors snapshot keeps `tokenizer.json`
    /// at the directory root, a `.gturbo` install keeps it under `tokenizer/`.
    ///
    /// `tokenizerFolder(forModelDirectory:)` answers only the second shape --
    /// it is about locating a *sidecar* -- so a caller that has a model
    /// directory and needs the folder `load(from:)` can actually read must use
    /// this instead. Passing the model directory to `load(from:)` works for a
    /// snapshot and fails for every install, which is the bug this exists to
    /// keep from being written twice.
    public static func resolvedTokenizerFolder(
        forModelDirectory modelDirectory: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> URL? {
        let root = modelDirectory.standardizedFileURL
        if hasTokenizerJSON(in: root, fileManager: fileManager) {
            return root
        }
        return tokenizerFolder(
            forModelDirectory: root,
            environment: environment,
            fileManager: fileManager)
    }

    static func loadUncached(
        from folder: URL,
        thinkingMode: ModelThinkingMode,
        reasoningEffort: ModelReasoningEffort? = nil
    ) async throws -> GFTokenizer {
        let underlying = try await AutoTokenizer.from(modelFolder: folder)
        let decoder = try GFByteLevelDecoderConfiguration.load(
            from: folder.appendingPathComponent("tokenizer.json"),
            tokenizer: underlying)
        return try GFTokenizer(
            tokenizer: underlying,
            byteLevelDecoderConfiguration: decoder,
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort,
            chatTemplateOverride: chatTemplateOverride(inFolder: folder))
    }

    /// The folder's `chat_template.jinja` rewritten for the Swift parser, or
    /// nil when it needs no rewrite or there is no such file (the library then
    /// reads `tokenizer_config.json`'s template as before).
    static func chatTemplateOverride(inFolder folder: URL) -> String? {
        let url = folder.appendingPathComponent("chat_template.jinja")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        let compatible = ChatTemplateCompatibility.parserCompatible(text)
        return compatible == text ? nil : compatible
    }

    private static func hasTokenizerJSON(in folder: URL, fileManager: FileManager) -> Bool {
        fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
    }

    public init(
        tokenizer: any Tokenizer,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil
    ) throws {
        try self.init(
            tokenizer: tokenizer,
            byteLevelDecoderConfiguration: .knownChatMLTokens(tokenizer: tokenizer),
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort)
    }

    init(
        tokenizer: any Tokenizer,
        byteLevelDecoderConfiguration: GFByteLevelDecoderConfiguration,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil,
        chatTemplateOverride: String? = nil
    ) throws {
        self.tokenizer = tokenizer
        self.chatTemplateOverride = chatTemplateOverride
        self.byteLevelDecoderConfiguration = byteLevelDecoderConfiguration

        let resolved = try Self.resolveChatMLTokens(tokenizer)
        try Self.validateStreamingDecoder(
            byteLevelDecoderConfiguration,
            tokenizer: tokenizer,
            resolved: resolved)
        self.bosID = resolved.bosID
        self.eosID = resolved.eosID
        self.padID = resolved.padID
        self.endOfTurnID = resolved.endOfTurnID
        self.toolCallStartID = resolved.toolCallStartID
        self.toolCallEndID = resolved.toolCallEndID
        self.toolResponseID = resolved.toolResponseID
        self.toolResponseEndID = resolved.toolResponseEndID
        self.channelStartID = resolved.channelStartID
        self.channelEndID = resolved.channelEndID
        self.thinkStartID = resolved.thinkStartID
        self.thinkEndID = resolved.thinkEndID
        self.stopTokenIDs = resolved.stopTokenIDs
        self.vocabSize = resolved.vocabSize
        self.decodableVocabSize = resolved.decodableVocabSize
        self.thinkingMode = thinkingMode
        // Every supported template ignores effort while thinking is off, so
        // an off-mode tokenizer stores none rather than an inert value.
        let activeEffort = thinkingMode.isEnabled ? reasoningEffort : nil
        self.reasoningEffort = activeEffort
        let template = chatTemplateOverride.map { ChatTemplateArgument.literal($0) }
        let renderedEffort = Self.acceptedTemplateEffort(
            tokenizer, template: template, thinkingEnabled: thinkingMode.isEnabled,
            requested: activeEffort)
        self.renderedReasoningEffort = renderedEffort
        let context = Self.templateContext(
            thinkingEnabled: thinkingMode.isEnabled,
            templateEffort: renderedEffort)
        self.generationSuffix = Self.deriveGenerationSuffix(
            tokenizer, template: template, thinkingEnabled: thinkingMode.isEnabled,
            context: context)
        self.effortSystemInstruction =
            thinkingMode.isEnabled
            ? Self.deriveEffortSystemInstruction(tokenizer, template: template, context: context)
            : nil
        self.rendersWithTemplate =
            chatTemplateOverride != nil && templateDiffersFromManualRender()
    }

    /// True when the bundled template renders a probe conversation (system,
    /// user, assistant, user) differently from the manual renderer. A template
    /// that fails to render keeps the manual renderer, as before.
    private func templateDiffersFromManualRender() -> Bool {
        guard tokenizer.hasChatTemplate else { return false }
        let probe = [
            Message(role: .system, content: "S"), Message(role: .user, content: "U1"),
            Message(role: .assistant, content: "A1"), Message(role: .user, content: "U2"),
        ]
        guard let manual = try? chatMLChatTemplate(probe),
            let ids = try? renderTemplate(
                messages: probe, tools: [], addGenerationPrompt: true, reasoningField: true)
        else { return false }
        return decode(ids, skipSpecialTokens: false) != manual
    }

    /// The Jinja context shared by every bundled-template render: the binary
    /// switch always, plus the effort override only when one is active (an
    /// absent key selects the template's own default level).
    private static func templateContext(
        thinkingEnabled: Bool,
        templateEffort: String?
    ) -> [String: any Sendable] {
        var context: [String: any Sendable] = ["enable_thinking": thinkingEnabled]
        if let templateEffort {
            context["reasoning_effort"] = templateEffort
        }
        return context
    }

    private var templateContext: [String: any Sendable] {
        Self.templateContext(
            thinkingEnabled: thinkingMode.isEnabled,
            templateEffort: renderedReasoningEffort)
    }

    /// The effort value to hand the bundled template: the requested one when
    /// a probe render accepts it, else nil (the template's own default) when
    /// that renders, else the requested one unchanged, so a template that
    /// rejects both still fails loudly rather than silently. A tokenizer with
    /// no template renders manually and keeps the requested value.
    private static func acceptedTemplateEffort(
        _ tokenizer: any Tokenizer,
        template: ChatTemplateArgument?,
        thinkingEnabled: Bool,
        requested: ModelReasoningEffort?
    ) -> String? {
        guard let requested else { return nil }
        guard tokenizer.hasChatTemplate else { return requested.rawValue }
        let probe: [Tokenizers.Message] = [["role": "user", "content": ""]]
        func renders(_ effort: String?) -> Bool {
            let rendered = try? tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: true,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: templateContext(
                    thinkingEnabled: thinkingEnabled, templateEffort: effort))
            return rendered != nil
        }
        if renders(requested.rawValue) { return requested.rawValue }
        return renders(nil) ? nil : requested.rawValue
    }

    private struct ResolvedSpecialTokens {
        let bosID: Int32
        let eosID: Int32
        let padID: Int32
        let endOfTurnID: Int32
        let toolCallStartID: Int32
        let toolCallEndID: Int32
        let toolResponseID: Int32
        let toolResponseEndID: Int32
        let channelStartID: Int32
        let channelEndID: Int32
        let thinkStartID: Int32?
        let thinkEndID: Int32?
        let stopTokenIDs: Set<Int32>
        let vocabSize: Int
        let decodableVocabSize: Int
    }

    private static func validateStreamingDecoder(
        _ decoder: GFByteLevelDecoderConfiguration,
        tokenizer: any Tokenizer,
        resolved: ResolvedSpecialTokens
    ) throws {
        let literalMarkers: [(Int32, String)] = [
            (resolved.toolCallStartID, "<tool_call>"),
            (resolved.toolCallEndID, "</tool_call>"),
            (resolved.toolResponseID, "<tool_response>"),
            (resolved.toolResponseEndID, "</tool_response>"),
            (resolved.channelStartID, "<think>"),
            (resolved.channelEndID, "</think>"),
        ]
        for (id, content) in literalMarkers {
            guard let added = decoder.addedTokens[id],
                added.content == content, !added.special
            else {
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML control token \(content) must be a literal ByteLevel barrier")
            }
        }

        let filteredMarkers = [resolved.eosID, resolved.endOfTurnID]
        for id in filteredMarkers {
            guard decoder.addedTokens[id]?.special == true else {
                let token = tokenizer.convertIdToToken(Int(id)) ?? "id \(id)"
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML stop token \(token) must be marked special")
            }
        }
    }

    /// Resolves a token string to its ID, rejecting the unk-token fallback
    /// some tokenizers substitute for out-of-vocabulary strings.
    private static func specialTokenID(_ tokenizer: any Tokenizer, _ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token),
            tokenizer.convertIdToToken(id) == token
        else { return nil }
        return id
    }

    /// The model's padded embedding/lm_head row count. The tokenizer's own
    /// vocab (248 077 for Qwen) is smaller; logits buffers and the
    /// embedding/lm_head are sized to the padded rows, and `vocabSize`
    /// reports at least this many.
    private static let paddedLogitsVocabSize = 248_320

    /// Derive the tokenizer's actual vocab by probing `convertIdToToken` for
    /// the first invalid id. Standard vocab files keep ids dense from 0, so
    /// the first nil is the vocab count. Bounded so a pathological tokenizer
    /// cannot make init scan forever; nil means "no reliable derivation".
    private static func derivedVocabSize(_ tokenizer: any Tokenizer) -> Int? {
        // 2,097,152 — far above any shipping vocab.
        let upperBound = 1 << 21
        for id in 0..<upperBound where tokenizer.convertIdToToken(id) == nil {
            return id
        }
        return nil
    }

    /// The sampler's ceiling: the derived vocabulary when it is trustworthy,
    /// else the padded width. "Trustworthy" means every special token the
    /// runtime relies on sits below it -- a vocabulary with a hole below the
    /// specials would otherwise put `<|im_end|>` out of reach and the
    /// generation could never stop, which is far worse than the rare
    /// undecodable id this ceiling exists to prevent.
    static func samplingCeiling(
        derived: Int?, padded: Int, specialIDs: [Int32]
    ) -> Int {
        guard let derived, derived > 0, derived <= padded,
            specialIDs.allSatisfy({ Int($0) < derived })
        else { return padded }
        return derived
    }

    private static func resolveChatMLTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // `<|im_start|>` is required even though no stored property holds it;
        // template rendering relies on the tokenizer recognizing its text.
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        let derived = Self.derivedVocabSize(tokenizer)
        let padded = max(derived ?? 0, Self.paddedLogitsVocabSize)
        let specials = [
            endOfText, imEnd, toolCallStart, toolCallEnd, toolResponse,
            toolResponseEnd, thinkStart, thinkEnd,
        ]
        return ResolvedSpecialTokens(
            bosID: endOfText,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: imEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [imEnd, endOfText],
            // At least the model's padded embedding/lm_head rows; larger when
            // the tokenizer's own vocab (derived from `convertIdToToken`)
            // exceeds them.
            vocabSize: padded,
            decodableVocabSize: Self.samplingCeiling(
                derived: derived, padded: padded, specialIDs: specials))
    }

    /// Encode UTF-8 text to token IDs.
    ///
    /// ChatML has no BOS, so `addBOS` is a no-op; BOS is never prepended.
    public func encode(_ text: String, addBOS: Bool = true) -> [Int32] {
        tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
    }

    /// Decode token IDs to text. `skipSpecialTokens` strips BOS/EOS/turn markers from the output.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: ids.map(Int.init), skipSpecialTokens: skipSpecialTokens)
    }

    // MARK: - Chat template

    public enum Role: String, Codable, Sendable {
        case system, developer, user, assistant, tool

        /// The name a chat template is handed for this role.
        ///
        /// OpenAI's `developer` role is the documented successor of `system`,
        /// and every chat template this project ships (Qwen 3.5/3.6/3.8,
        /// AgentWorld, Ornith, KAT) defines only `system`, `user`, `assistant`
        /// and `tool`. Handing the name through raised the template's own
        /// `raise_exception('Unexpected message role.')`, which the Chat
        /// Completions surface answered as HTTP 500 — for a role the OpenAI API
        /// defines and pi-ai sends on every reasoning request. The protocol
        /// model keeps the role it was given; only the render is normalized.
        public var templateRole: String {
            self == .developer ? Role.system.rawValue : rawValue
        }
    }
    public struct HistoricalToolCall: Codable, Sendable, Equatable {
        public let id: String
        public let name: String
        public let arguments: JSONValue

        public init(id: String, name: String, arguments: JSONValue) {
            self.id = id
            self.name = name
            self.arguments = arguments
        }
    }

    public struct FunctionDefinition: Codable, Sendable, Equatable {
        public let name: String
        public let description: String
        public let parameters: JSONValue

        public init(name: String, description: String, parameters: JSONValue) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    public struct Message: Codable, Sendable, Equatable {
        public let role: Role
        public let content: String?
        public let toolCalls: [HistoricalToolCall]
        public let toolCallID: String?
        public let name: String?

        public init(role: Role, content: String) {
            self.role = role
            self.content = content
            self.toolCalls = []
            self.toolCallID = nil
            self.name = nil
        }

        public init(
            role: Role,
            content: String?,
            toolCalls: [HistoricalToolCall] = [],
            toolCallID: String? = nil,
            name: String? = nil
        ) {
            self.role = role
            self.content = content
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
        }
    }

    /// Text-only, no-tool rendering of the pinned checkpoint's bundled
    /// `chat_template.jinja`, with thinking disabled. Keeping this narrow makes
    /// unsupported tool/media behavior explicit instead of approximating it.
    private static let imStartMark = "<|im_start|>"
    private static let imEndMark = "<|im_end|>"
    /// Generation prompt with thinking disabled, matching the Jinja template's
    /// `add_generation_prompt` + `enable_thinking=false` branch. Used only
    /// when the tokenizer has no chat template or template rendering fails
    /// (R6); `generationSuffix` carries the template-derived value otherwise.
    private static let fallbackChatMLGenerationSuffix =
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    /// Same as `fallbackChatMLGenerationSuffix`, but for thinking mode ON:
    /// the template's `enable_thinking=true` branch leaves the `<think>`
    /// block open so the model must reason before answering.
    private static let fallbackChatMLGenerationSuffixThinking =
        "<|im_start|>assistant\n<think>\n"

    /// Derive the generation-prompt suffix from the tokenizer's bundled
    /// `chat_template.jinja` (`add_generation_prompt` with thinking per
    /// `thinkingEnabled`), falling back to the pinned constant when no
    /// template is available or rendering fails. The probe renders one empty
    /// user turn both with and without the generation prompt; the generation
    /// prompt is appended after the message loop, so the suffix is the
    /// token-level difference between the two renders.
    private static func deriveGenerationSuffix(
        _ tokenizer: any Tokenizer,
        template: ChatTemplateArgument?,
        thinkingEnabled: Bool,
        context: [String: any Sendable]
    ) -> String {
        let fallback =
            thinkingEnabled
            ? Self.fallbackChatMLGenerationSuffixThinking
            : Self.fallbackChatMLGenerationSuffix
        guard tokenizer.hasChatTemplate else {
            return fallback
        }
        let probe: [Tokenizers.Message] = [["role": "user", "content": ""]]
        do {
            let withPrompt = try tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: true,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: context)
            let withoutPrompt = try tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: false,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: context)
            guard withPrompt.count > withoutPrompt.count else {
                return fallback
            }
            // The generation prompt is appended after the message loop, so the
            // with-prompt render is the without-prompt render plus the suffix.
            let suffixIDs = Array(withPrompt[withoutPrompt.count...])
            return tokenizer.decode(tokens: suffixIDs, skipSpecialTokens: false)
        } catch {
            return fallback
        }
    }

    /// Derive the instruction the bundled template injects at the head of the
    /// system block for the active context. The probe renders one user turn
    /// with no system message: effort-aware templates open the render with a
    /// synthetic system block holding only the instruction, while binary
    /// templates render no leading system block at all (nil).
    private static func deriveEffortSystemInstruction(
        _ tokenizer: any Tokenizer,
        template: ChatTemplateArgument?,
        context: [String: any Sendable]
    ) -> String? {
        guard tokenizer.hasChatTemplate else { return nil }
        let probe: [Tokenizers.Message] = [["role": "user", "content": "x"]]
        guard
            let ids = try? tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: false,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: context)
        else { return nil }
        let text = tokenizer.decode(tokens: ids, skipSpecialTokens: false)
        let blockStart = Self.imStartMark + "system\n"
        guard text.hasPrefix(blockStart),
            let blockEnd = text.range(of: Self.imEndMark)
        else { return nil }
        let instruction = String(
            text[text.index(text.startIndex, offsetBy: blockStart.count)..<blockEnd.lowerBound])
        return instruction.isEmpty ? nil : instruction
    }

    /// The bundled template's assistant split:
    /// `content.split('</think>')[0] … split('<think>')[-1]` for the reasoning
    /// and `content.split('</think>')[-1].lstrip('\n')` for the answer. The
    /// reasoning is whitespace-trimmed either way (`reasoning_content|trim`).
    public static func splitThinking(_ content: String) -> (reasoning: String, answer: String) {
        guard let firstClose = content.range(of: "</think>") else { return ("", content) }
        let beforeFirst = String(content[content.startIndex..<firstClose.lowerBound])
        let afterLast =
            content.range(of: "</think>", options: .backwards)
            .map { String(content[$0.upperBound...]) } ?? content
        let reasoning = (beforeFirst.components(separatedBy: "<think>").last ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (reasoning, String(afterLast.drop(while: { $0 == "\n" })))
    }

    public func applyChatTemplate(_ messages: [Message]) throws -> String {
        // Every message is rendered through the ChatML template before
        // encoding: the bundled one where the manual renderer does not
        // reproduce it (`rendersWithTemplate`), the manual one otherwise.
        guard rendersWithTemplate else { return try chatMLChatTemplate(messages) }
        let ids = try renderTemplate(
            messages: messages, tools: [], addGenerationPrompt: true, reasoningField: true)
        return decode(ids, skipSpecialTokens: false)
    }

    private func chatMLChatTemplate(_ messages: [Message]) throws -> String {
        var s = ""
        // Effort-aware templates open the conversation with the derived
        // instruction: inside the leading system block when the chat has one,
        // otherwise as a synthetic system block of its own. A leading
        // `developer` message *is* that system block (`Role.templateRole`), so
        // it must not also get a synthetic one in front of it.
        let opensWithGuidance =
            messages.first.map {
                $0.role == .system || $0.role == .developer
            } ?? false
        if let instruction = effortSystemInstruction, !opensWithGuidance {
            s += Self.imStartMark + "system\n" + instruction + Self.imEndMark + "\n"
        }
        // The bundled template's `ns.last_query_index`: the last user turn that
        // is not a `<tool_response>` echo. Everything after it is the turn being
        // *continued* rather than history, which is the distinction the assistant
        // branch below turns on. Default is the final index, so a chat ending on a
        // user turn has nothing after it.
        var lastQueryIndex = messages.count - 1
        for index in stride(from: messages.count - 1, through: 0, by: -1)
        where messages[index].role == .user {
            let trimmed = (messages[index].content ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("<tool_response>"), trimmed.hasSuffix("</tool_response>") {
                continue
            }
            lastQueryIndex = index
            break
        }
        for (index, message) in messages.enumerated() {
            guard let rawContent = message.content else {
                throw GFTokenizerError.invalidChatTemplate("text-only messages require content")
            }
            // The bundled Jinja template trims every message's rendered
            // content (`render_content(...)|trim`); the manual renderer
            // mirrors that exactly so both paths agree byte-for-byte.
            var content = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
            // `developer` is `system` in everything but name here
            // (`Role.templateRole`), so it takes the same place rule and the
            // same effort-instruction fold.
            let isGuidance = message.role == .system || message.role == .developer
            if isGuidance && index != 0 {
                throw GFTokenizerError.invalidChatTemplate("system message must be first")
            }
            if index == 0, isGuidance,
                let instruction = effortSystemInstruction
            {
                content = content.isEmpty ? instruction : instruction + "\n\n" + content
            }
            if message.role == .assistant {
                // Historical assistant turns carry their reasoning *stripped*:
                // the template takes everything after the last `</think>` as the
                // answer and wraps it back in `<think>…</think>` only when the
                // turn comes after the last real user query (the turn being
                // continued). This renderer emitted the raw content, so a
                // previous turn's whole chain of thought stayed in every prompt
                // — context the template exists to remove, and a prompt shape
                // the model was not trained on. `preserve_thinking`, which the
                // template also honours, has no equivalent here.
                let (reasoning, answer) = Self.splitThinking(content)
                content =
                    index > lastQueryIndex
                    ? "<think>\n" + reasoning + "\n</think>\n\n" + answer
                    : answer
            }
            s +=
                Self.imStartMark + message.role.templateRole + "\n" + content + Self.imEndMark
                + "\n"
        }
        s += generationSuffix
        return s
    }

    public func encodeToolChat(
        messages: [Message],
        tools: [FunctionDefinition]
    ) throws -> [Int32] {
        try renderToolChat(messages: messages, tools: tools, addGenerationPrompt: true)
    }

    private func renderToolChat(
        messages: [Message],
        tools: [FunctionDefinition],
        addGenerationPrompt: Bool
    ) throws -> [Int32] {
        try renderTemplate(
            messages: messages, tools: tools, addGenerationPrompt: addGenerationPrompt,
            reasoningField: rendersWithTemplate)
    }

    /// Renders through the bundled template. `reasoningField` hands an
    /// assistant turn's `<think>` block to the template as `reasoning_content`
    /// and the rest as its content, for templates that read reasoning from
    /// that field rather than from the content (Qwen4); the others split the
    /// content themselves and get it whole, as before.
    private func renderTemplate(
        messages: [Message],
        tools: [FunctionDefinition],
        addGenerationPrompt: Bool,
        reasoningField: Bool
    ) throws -> [Int32] {
        guard tokenizer.hasChatTemplate else {
            throw GFTokenizerError.missingToolTemplate
        }
        let upstreamMessages: [Tokenizers.Message] = try messages.map { message in
            var value: Tokenizers.Message = [
                "role": message.role.templateRole,
                "content": message.content,
            ]
            if reasoningField, message.role == .assistant, let content = message.content,
                content.contains("</think>")
            {
                let (reasoning, answer) = Self.splitThinking(content)
                value["content"] = answer
                value["reasoning_content"] = reasoning
            }
            if !message.toolCalls.isEmpty {
                value["tool_calls"] = try message.toolCalls.map { call -> [String: any Sendable] in
                    [
                        "id": call.id,
                        "type": "function",
                        "function": [
                            "name": call.name,
                            "arguments": try call.arguments.jinjaSendableValue(),
                        ] as [String: any Sendable],
                    ]
                }
            }
            if let toolCallID = message.toolCallID { value["tool_call_id"] = toolCallID }
            if let name = message.name { value["name"] = name }
            return value
        }
        let upstreamTools: [ToolSpec] = try tools.map { tool in
            [
                "type": "function",
                "function": [
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": try tool.parameters.jinjaSendableValue(),
                ] as [String: any Sendable],
            ]
        }
        return try tokenizer.applyChatTemplate(
            messages: upstreamMessages,
            chatTemplate: chatTemplateOverride.map { .literal($0) },
            addGenerationPrompt: addGenerationPrompt,
            truncation: false,
            maxLength: nil,
            tools: upstreamTools,
            additionalContext: templateContext
        ).map(Int32.init)
    }

    public func encodeTextContinuation(userContent: String) -> [Int32] {
        // The template trims user content (`render_content(...)|trim`), so the
        // continuation bridge mirrors it; see `chatMLChatTemplate`.
        let content = userContent.trimmingCharacters(in: .whitespacesAndNewlines)
        return [endOfTurnID]
            + encode(
                "\n\(Self.imStartMark)user\n\(content)\(Self.imEndMark)\n"
                    + generationSuffix,
                addBOS: false)
    }

    /// The tokens that follow a cached tool-calling turn: its closing
    /// `<|im_end|>`, the tool results in `incomingMessages` after that turn,
    /// any text turns the client appended after them (a user interjecting
    /// mid-loop), and the generation suffix. The cached KV already holds the
    /// turn as it was *generated*, so only this tail is prefilled.
    ///
    /// The tail is cut from a render of a stand-in conversation -- one user
    /// query, the cached assistant turn, the continuation -- rather than the
    /// request's own render: the template's `<think>` stripping depends on each
    /// assistant turn's position relative to the last user query, so the full
    /// render is not guaranteed to extend the cached tokens. What follows the
    /// assistant turn renders the same whatever precedes it.
    ///
    /// The stand-in's head must render the assistant turn the way the full
    /// stand-in does. With only tool results after it, the turn is after the
    /// last user query in both. With a user message after the tool results it
    /// is *before* it, and most bundled templates then drop its thinking; so
    /// the head is cut from a render that also ends in a user query, at that
    /// query's `<|im_start|>`.
    /// The bridge from a cached text turn to the user turns that follow it,
    /// for a tokenizer that renders through its bundled template
    /// (`rendersWithTemplate`): the turn's closing `<|im_end|>` onward, ending
    /// on the generation prompt.
    ///
    /// The tail cannot be rendered on its own there. Qwen 4's template opens
    /// every render with its "Reasoning effort is set to ..." system block, so
    /// `applyChatTemplate(continuation)` put a second system block in the
    /// middle of the conversation: a prompt the client never sent, resumed as
    /// a cache hit. Rendered here against a stand-in turn instead, exactly as
    /// `encodeToolResultContinuation` renders tool results, so the opening
    /// block is in both renders and cancels out.
    public func encodeTextContinuation(
        assistant: Message,
        continuation: [Message]
    ) throws -> [Int32] {
        guard !continuation.isEmpty else {
            throw GFTokenizerError.invalidChatTemplate("text continuation needs a turn")
        }
        let anchor = [
            Message(role: .user, content: "."),
            Message(role: .assistant, content: assistant.content ?? ""),
        ]
        let head = try renderTemplate(
            messages: anchor, tools: [], addGenerationPrompt: false,
            reasoningField: rendersWithTemplate)
        let full = try renderTemplate(
            messages: anchor + continuation, tools: [], addGenerationPrompt: true,
            reasoningField: rendersWithTemplate)
        guard head.count >= 2, full.count > head.count, full.starts(with: head),
            head[head.count - 2] == endOfTurnID
        else {
            throw GFTokenizerError.invalidChatTemplate(
                "the continuation does not extend the assistant turn's render")
        }
        return Array(full[(head.count - 2)...])
    }

    public func encodeToolResultContinuation(
        cachedMessages: [Message],
        assistant: Message,
        incomingMessages: [Message],
        tools: [FunctionDefinition]
    ) throws -> [Int32] {
        let continuation = Array(incomingMessages.dropFirst(cachedMessages.count + 1))
        guard !continuation.isEmpty else {
            throw GFTokenizerError.invalidChatTemplate(
                "tool-result continuation needs tool results")
        }
        let anchor = [
            Message(role: .user, content: "."),
            Message(
                role: .assistant, content: assistant.content ?? "",
                toolCalls: assistant.toolCalls),
        ]
        let head: [Int32]
        if continuation.contains(where: { $0.role == .user }) {
            let probe = try renderToolChat(
                messages: anchor + [Message(role: .user, content: ".")],
                tools: [], addGenerationPrompt: false)
            let imStart = encode(Self.imStartMark, addBOS: false)
            guard imStart.count == 1, let cut = probe.lastIndex(of: imStart[0]) else {
                throw GFTokenizerError.invalidChatTemplate(
                    "cannot locate the probe query in the assistant turn's render")
            }
            head = Array(probe[..<cut])
        } else {
            head = try renderToolChat(messages: anchor, tools: [], addGenerationPrompt: false)
        }
        let full = try renderToolChat(
            messages: anchor + continuation, tools: [], addGenerationPrompt: true)
        // `head` ends on the turn's `<|im_end|>` and newline; the bridge starts
        // at that `<|im_end|>`, which is the uncommitted boundary token.
        guard head.count >= 2, full.count > head.count, full.starts(with: head),
            head[head.count - 2] == endOfTurnID
        else {
            throw GFTokenizerError.invalidChatTemplate(
                "tool results do not extend the assistant turn's render")
        }
        return Array(full[(head.count - 2)...])
    }
}

private enum GFTokenizerLoadSource: Hashable {
    case local(String, ModelThinkingMode, ModelReasoningEffort?)
}

private actor GFTokenizerLoadCoordinator {
    static let shared = GFTokenizerLoadCoordinator()

    private var tasks: [GFTokenizerLoadSource: Task<GFTokenizer, Error>] = [:]

    func load(_ source: GFTokenizerLoadSource) async throws -> GFTokenizer {
        if let task = tasks[source] {
            return try await task.value
        }

        // Keep the CPU-heavy tokenizer build off the coordinator actor; callers
        // share the task result instead of owning its cancellation.
        let task = Task.detached(priority: .userInitiated) { () throws -> GFTokenizer in
            switch source {
            case .local(let path, let thinkingMode, let reasoningEffort):
                return try await GFTokenizer.loadUncached(
                    from: URL(fileURLWithPath: path),
                    thinkingMode: thinkingMode,
                    reasoningEffort: reasoningEffort)
            }
        }
        tasks[source] = task

        do {
            return try await task.value
        } catch {
            tasks[source] = nil
            throw error
        }
    }
}
