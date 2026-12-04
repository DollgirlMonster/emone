/// Every layer visit of one Inkling 2 token, in order: which physical layer
/// and cache slot it uses, what each depth mix sees, and where the loop's
/// messages come from. Mirrors `benchmark/inkling2_model.py`, `schedule`,
/// which is transcribed from llama.cpp's graphs and checked by hand.
///
/// The dataflow only: no weights, no numbers. The decode loop walks it.
struct Inkling2Schedule: Equatable, Sendable {
    /// A residual-stream value one token produces.
    enum Stream: Hashable, Sendable, CustomStringConvertible {
        /// The normalized token embedding.
        case embed
        /// Visit `v`'s output.
        case out(Int)
        /// Visit `v`'s FFN input: the stream after attention.
        case mid(Int)

        var description: String {
            switch self {
            case .embed: return "embed"
            case .out(let v): return "out\(v)"
            case .mid(let v): return "mid\(v)"
            }
        }
    }

    struct Visit: Equatable, Sendable {
        var visit: Int
        /// The loop pass, or nil outside the loop core.
        var pass: Int?
        var layer: Int
        var slot: Int
        var local: Bool
        var input: Stream
        /// The attention-input depth mix and its query count (1 local, 3
        /// global for Q, K and V), or nil on layer 0, which has none.
        var attnMix: [Stream]?
        var attnQueries: Int
        /// The first layer of a block: the FFN input is attention alone, and
        /// the input joins the mixed blocks.
        var blockStart: Bool
        var ffnMix: [Stream]
        /// The loop bank the four controller messages are mixed from, on
        /// passes after the first.
        var messages: [Stream]?
    }

    var visits: [Visit]
    var outputMix: [Stream]

    init(_ c: Inkling2Config) {
        var visits: [Visit] = []
        var blocks: [Stream] = []
        var cur = Stream.embed

        func layer(slot: Int, ip: Int, messages: [Stream]?, pass: Int?) {
            let v = visits.count
            let il = c.layer(ofSlot: slot)
            let local = c.isLocal(il)
            let blockStart = ip % c.blockSize == 0
            let attnMix: [Stream]? = il == 0 ? nil : blocks + [cur]
            let input = cur
            if blockStart { blocks.append(input) }
            visits.append(Visit(
                visit: v, pass: pass, layer: il, slot: slot, local: local, input: input,
                attnMix: attnMix, attnQueries: local ? 1 : 3, blockStart: blockStart,
                ffnMix: blocks + [.mid(v)], messages: messages))
            cur = .out(v)
        }

        for il in 0..<c.loopStart {
            layer(slot: il, ip: il, messages: nil, pass: nil)
        }
        let prelude = cur
        let preludeBlocks = blocks
        for p in 0..<c.passes {
            var bank: [Stream]?
            if p > 0 {
                // The previous pass's blocks after the first core block, and its output.
                bank = Array(blocks[(preludeBlocks.count + 1)...]) + [cur]
                cur = prelude
                blocks = preludeBlocks
            }
            for ip in c.loopStart..<c.loopEnd {
                let slot = p == 0 ? ip : c.layers + (p - 1) * c.core + (ip - c.loopStart)
                layer(slot: slot, ip: ip, messages: bank, pass: p)
            }
        }
        for il in c.loopEnd..<c.layers {
            layer(slot: il, ip: il, messages: nil, pass: nil)
        }
        self.visits = visits
        self.outputMix = blocks + [cur]
    }
}
