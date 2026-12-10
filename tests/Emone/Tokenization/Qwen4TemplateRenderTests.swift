import Foundation
import Testing

@testable import Emone

/// Qwen4-35B-A3B's chat template uses `call` as a loop variable, which the
/// Swift Jinja parser reserves, so every render used to fail and fall back to
/// the pinned Qwen 3.x suffix: the model never saw "Reasoning effort is set to
/// off." and reasoned in its reply (TinyTitan-5f3). The fixture
/// `Qwen4ChatMLTokenizer` is a byte copy of the installed template
/// (md5 1f1e9ecbf396a1f5fe1317d7c0af4ea3, 4- and 8-bit identical, 2026-12-07)
/// over the synthetic ChatML vocabulary.
@Suite("Qwen 4 renders through its own template")
struct Qwen4TemplateRenderTests {
    private typealias Message = GFTokenizer.Message

    private static func folder(_ fixture: String) throws -> URL {
        try #require(
            Bundle.module.url(
                forResource: fixture, withExtension: nil, subdirectory: "Fixtures"))
    }

    private static func load(
        _ fixture: String, thinking: ModelThinkingMode = .off,
        effort: ModelReasoningEffort? = nil
    ) async throws -> GFTokenizer {
        try await GFTokenizer.load(
            from: folder(fixture), thinkingMode: thinking, reasoningEffort: effort)
    }

    @Test("Thinking off tells the model so, and closes an empty think block")
    func thinkingOffRendersTheEffortLine() async throws {
        let tok = try await Self.load("Qwen4ChatMLTokenizer")
        #expect(tok.rendersWithTemplate)
        let prompt = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(
            prompt
                == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>")
    }

    @Test("Thinking on leaves the think block open at the template's default effort")
    func thinkingOnRendersHigh() async throws {
        let tok = try await Self.load("Qwen4ChatMLTokenizer", thinking: .on)
        let prompt = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(
            prompt.hasPrefix("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        #expect(prompt.hasSuffix("<|im_start|>assistant\n<think>"))
    }

    @Test("Medium, which the template rejects, renders at the template's default")
    func mediumFallsBackToTheTemplateDefault() async throws {
        let tok = try await Self.load("Qwen4ChatMLTokenizer", thinking: .on, effort: .medium)
        #expect(tok.reasoningEffort == .medium)
        #expect(tok.renderedReasoningEffort == nil)
        #expect(tok.rendersWithTemplate)
        let prompt = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(
            prompt.hasPrefix("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        #expect(prompt.hasSuffix("<|im_start|>assistant\n<think>"))
        let ids = try tok.encodeToolChat(
            messages: [Message(role: .user, content: "Weather?")],
            tools: [
                GFTokenizer.FunctionDefinition(
                    name: "get_weather", description: "Weather for a city",
                    parameters: .object(["type": .string("object")]))
            ])
        let text = tok.decode(ids, skipSpecialTokens: false)
        #expect(text.contains("Reasoning effort is set to high."))
    }

    @Test("Efforts the template accepts are passed through unchanged")
    func acceptedEffortsPassThrough() async throws {
        for effort in [ModelReasoningEffort.low, .xhigh] {
            let tok = try await Self.load("Qwen4ChatMLTokenizer", thinking: .on, effort: effort)
            #expect(tok.renderedReasoningEffort == effort.rawValue)
            let prompt = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
            #expect(prompt.contains("Reasoning effort is set to \(effort.rawValue)."))
        }
    }

    @Test("A system message follows the effort block, and earlier reasoning is kept")
    func historyKeepsReasoningInItsField() async throws {
        let tok = try await Self.load("Qwen4ChatMLTokenizer")
        let prompt = try tok.applyChatTemplate([
            Message(role: .system, content: "Be brief."),
            Message(role: .user, content: "2+2?"),
            Message(role: .assistant, content: "<think>\nadd them\n</think>\n\n4"),
            Message(role: .user, content: "3+3?"),
        ])
        #expect(
            prompt
                == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>system\nBe brief.<|im_end|>\n"
                + "<|im_start|>user\n2+2?<|im_end|>\n"
                + "<|im_start|>assistant\n<think>add them</think>4<|im_end|>\n"
                + "<|im_start|>user\n3+3?<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>")
    }

    @Test("Tool chats render through the rewritten template too")
    func toolChatRenders() async throws {
        let tok = try await Self.load("Qwen4ChatMLTokenizer")
        let ids = try tok.encodeToolChat(
            messages: [Message(role: .user, content: "Weather?")],
            tools: [
                GFTokenizer.FunctionDefinition(
                    name: "get_weather", description: "Weather for a city",
                    parameters: .object(["type": .string("object")]))
            ])
        let text = tok.decode(ids, skipSpecialTokens: false)
        #expect(text.hasPrefix("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools"))
        #expect(text.contains("get_weather"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think></think>"))
    }

    /// The other installed templates must keep the manual renderer, so their
    /// prompts (and every prefix cache and golden built on them) do not move.
    @Test(
        "Every template the manual renderer reproduces keeps it",
        arguments: [
            "ChatMLTokenizer", "AgentWorldChatMLTokenizer", "OrnithChatMLTokenizer",
            "Qwen38ChatMLTokenizer", "Qwen35ChatMLTokenizer",
        ])
    func otherTemplatesKeepTheManualRenderer(_ fixture: String) async throws {
        for thinking in [ModelThinkingMode.off, .on] {
            let tok = try await Self.load(fixture, thinking: thinking)
            #expect(!tok.rendersWithTemplate, "\(fixture) thinking \(thinking)")
        }
    }
}

@Suite("Chat template rewrite for the Swift Jinja parser")
struct ChatTemplateCompatibilityTests {
    private typealias Compat = ChatTemplateCompatibility

    @Test("A loop variable named call is renamed everywhere it is a name")
    func renamesTheName() {
        let template =
            "{%- for call in tools or [] -%}{%- if call is mapping -%}{{ call.id }}{%- endif -%}{%- endfor -%}"
        #expect(
            Compat.parserCompatible(template)
                == "{%- for emone_call in tools or [] -%}{%- if emone_call is mapping -%}"
                + "{{ emone_call.id }}{%- endif -%}{%- endfor -%}")
    }

    @Test("Strings, comments, text, the call statement and attributes are left alone")
    func leavesTheRestAlone() {
        let untouched = [
            "You may call a tool. {{ 'call me' }} {{ \"call\" }}",
            "{# call #}{%- call render() -%}x{%- endcall -%}",
            "{{ x.call }}{{ tool_call }}{{ calls }}",
            "{{ 'it\\'s a call' }}",
            "no tags at all",
        ]
        for template in untouched {
            #expect(Compat.parserCompatible(template) == template, "\(template)")
        }
    }

    @Test("A template with no call comes back as it was")
    func identity() {
        let template = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}"
        #expect(Compat.parserCompatible(template) == template)
    }

    @Test("The installed Qwen 4 template changes in exactly its three call lines")
    func qwen4Diff() throws {
        let url = try #require(
            Bundle.module.url(
                forResource: "Qwen4ChatMLTokenizer", withExtension: nil, subdirectory: "Fixtures"))
        let raw = try String(
            contentsOf: url.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let patched = Compat.parserCompatible(raw)
        let before = raw.components(separatedBy: "\r\n")
        let after = patched.components(separatedBy: "\r\n")
        #expect(before.count == after.count)
        let changed = zip(before, after).filter { $0 != $1 }
        #expect(changed.count == 3)
        for (old, new) in changed {
            #expect(new.contains("emone_call"))
            #expect(new.replacingOccurrences(of: "emone_call", with: "call") == old)
        }
    }
}
