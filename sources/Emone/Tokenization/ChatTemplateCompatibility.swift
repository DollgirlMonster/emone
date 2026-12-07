import Foundation

/// Rewrites a chat template so the Swift Jinja parser reads what Python's
/// Jinja reads, without changing what it renders.
///
/// Python's Jinja reserves `call` only as the first word of a `{% call %}`
/// statement, so templates use it as an ordinary name (Qwen4-35B-A3B:
/// `{%- for call in message.get('tool_calls') or [] -%}`). The Swift parser
/// treats every `call` as the keyword and refuses the whole template
/// ("Expected identifier but found call"), and before this every render of
/// such a template fell back to the pinned ChatML suffix: Qwen 4 lost its
/// "Reasoning effort is set to off." line and reasoned in its reply.
///
/// The rewrite renames that name inside `{% %}` and `{{ }}` tags only, never
/// inside a string literal, a comment or the text between tags, and never
/// where it is the statement keyword or an attribute (`x.call`). The new name
/// is local to the template, so the render is unchanged. The installed file is
/// not touched: it is covered by the install receipt.
enum ChatTemplateCompatibility {
    /// What a renamed `call` becomes.
    static let renamedCall = "emone_call"

    /// The template with every name the Swift parser reserves renamed, or the
    /// template itself when there is none.
    static func parserCompatible(_ template: String) -> String {
        guard template.contains("call") else { return template }
        let chars = Array(template)
        var out = ""
        out.reserveCapacity(chars.count + 64)
        var i = 0
        while i < chars.count {
            guard chars[i] == "{", i + 1 < chars.count else {
                out.append(chars[i])
                i += 1
                continue
            }
            switch chars[i + 1] {
            case "#":
                let end = closing(chars, from: i + 2, mark: "#") ?? chars.count
                out.append(contentsOf: chars[i..<end])
                i = end
            case "%", "{":
                let mark: Character = chars[i + 1] == "%" ? "%" : "}"
                let end = closing(chars, from: i + 2, mark: mark) ?? chars.count
                out.append(contentsOf: chars[i..<(i + 2)])
                out += renameInTag(
                    chars[(i + 2)..<max(i + 2, end - 2)],
                    isStatement: mark == "%")
                out.append(contentsOf: chars[max(i + 2, end - 2)..<end])
                i = end
            default:
                out.append(chars[i])
                i += 1
            }
        }
        return out
    }

    /// The index just past the tag's closing `<mark>}`, skipping string
    /// literals, or nil when the tag never closes.
    private static func closing(_ chars: [Character], from start: Int, mark: Character) -> Int? {
        var i = start
        var quote: Character?
        while i < chars.count {
            let c = chars[i]
            if let q = quote {
                if c == "\\" {
                    i += 2
                    continue
                }
                if c == q { quote = nil }
            } else if mark != "#" && (c == "'" || c == "\"") {
                quote = c
            } else if c == mark, i + 1 < chars.count, chars[i + 1] == "}" {
                return i + 2
            }
            i += 1
        }
        return nil
    }

    /// One tag's body with `call` renamed wherever it is a name.
    private static func renameInTag(_ body: ArraySlice<Character>, isStatement: Bool) -> String {
        var out = ""
        var quote: Character?
        var sawWord = false
        var previous: Character?
        var i = body.startIndex
        while i < body.endIndex {
            let c = body[i]
            if let q = quote {
                out.append(c)
                if c == "\\", body.index(after: i) < body.endIndex {
                    out.append(body[body.index(after: i)])
                    i = body.index(i, offsetBy: 2)
                    continue
                }
                if c == q { quote = nil }
                previous = c
                i = body.index(after: i)
                continue
            }
            if c == "'" || c == "\"" {
                quote = c
                out.append(c)
                previous = c
                i = body.index(after: i)
                continue
            }
            if c.isLetter || c == "_" {
                var j = i
                while j < body.endIndex, body[j].isLetter || body[j].isNumber || body[j] == "_" {
                    j = body.index(after: j)
                }
                let word = String(body[i..<j])
                let isKeyword = isStatement && !sawWord
                let isAttribute = previous == "."
                out += (word == "call" && !isKeyword && !isAttribute) ? renamedCall : word
                sawWord = true
                previous = body[body.index(before: j)]
                i = j
                continue
            }
            out.append(c)
            if !c.isWhitespace { previous = c }
            i = body.index(after: i)
        }
        return out
    }
}
