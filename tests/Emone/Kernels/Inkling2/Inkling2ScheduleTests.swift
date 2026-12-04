import Foundation
import Testing

@testable import Emone

/// Holds `Inkling2Config` to the real `config.json` and `Inkling2Schedule` to
/// `schedule.json`, which `benchmark/inkling2_model_fixtures.py` writes from
/// the Python schedule (itself checked by hand in `test_inkling2_model`).
@Suite struct Inkling2ScheduleTests {

    static func url(_ name: String) throws -> URL {
        try #require(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Inkling2Fixtures"))
    }

    static func config() throws -> Inkling2Config {
        try Inkling2Config.load(url("config"))
    }

    @Test func readsTheRealConfig() throws {
        let c = try Self.config()
        #expect(c.hidden == 2304 && c.layers == 24 && c.heads == 24 && c.kvHeads == 8 && c.headDim == 128)
        #expect(c.experts == 128 && c.topK == 8 && c.expertWidth == 1152 && c.routeScale == 8)
        #expect(c.situBeta == 4 && c.situLinearBeta == 25)
        #expect(abs(c.qkClip - 16 * 2.0.squareRoot()) < 1e-12)
        #expect(c.relClip == 8 && c.dRel == 16 && c.relExtent == 1024 && c.window == 1024)
        #expect(c.logScaleFloor == 8192 && c.logScaleAlpha == 0.1 && c.rmsEps == 1e-6)
        #expect(c.loopStart == 6 && c.loopEnd == 18 && c.passes == 3 && c.gateRank == 64)
        #expect(c.vocab == 201_024 && c.vocabUnpadded == 200_058 && c.finalSoftcap == 30 && c.eos == 200_006)
        #expect(Set(0..<24).subtracting(c.localLayers) == [5, 11, 17, 23])
        #expect(c.visits == 48)
        #expect(c.convOffsets == .init(k: 0, v: 1024, attn: 2048, ffn: 4352, total: 6656))
    }

    @Test(arguments: [
        ("model_type", "\"inkling2_loop\"", "\"qwen3\""),
        ("n_shared_experts", "0", "1"),
        ("q_bias", "false", "true"),
        ("is_varloop", "false", "true"),
        ("core_start", "6", "7"),
        ("rel_l2_clip_threshold", "8.0", "0.0"),
        ("num_key_value_heads", "8", "7"),
    ])
    func refusesWhatIsNotImplemented(key: String, from: String, to: String) throws {
        var edited = try String(contentsOf: Self.url("config"), encoding: .utf8)
        // The first match is in text_config (mtp_config repeats some keys later).
        let range = try #require(edited.range(of: "\"\(key)\": \(from)"))
        edited.replaceSubrange(range, with: "\"\(key)\": \(to)")
        #expect(throws: Inkling2Config.Invalid.self) {
            try Inkling2Config.decode(Data(edited.utf8))
        }
    }

    struct File: Decodable {
        struct Mix: Decodable {
            var queries: Int
            var states: [String]
        }
        struct Bank: Decodable {
            var states: [String]
        }
        struct Visit: Decodable {
            var visit: Int
            var pass: Int?
            var layer: Int
            var slot: Int
            var local: Bool
            var input: String
            var attn_mix: Mix?
            var block_start: Bool
            var ffn_mix: [String]
            var messages: Bank?
        }
        var visits: [Visit]
        var output_mix: [String]
    }

    @Test func scheduleMatchesTheFixture() throws {
        let want = try JSONDecoder().decode(File.self, from: Data(contentsOf: Self.url("schedule")))
        let got = Inkling2Schedule(try Self.config())
        #expect(got.visits.count == want.visits.count)
        for (g, w) in zip(got.visits, want.visits) {
            let names = { (s: [Inkling2Schedule.Stream]?) in s?.map(\.description) }
            #expect(g.visit == w.visit && g.pass == w.pass && g.layer == w.layer && g.slot == w.slot, "visit \(w.visit)")
            #expect(g.local == w.local && g.blockStart == w.block_start, "visit \(w.visit)")
            #expect(g.input.description == w.input, "visit \(w.visit): input")
            #expect(names(g.attnMix) == w.attn_mix?.states, "visit \(w.visit): attention mix")
            if let mix = w.attn_mix { #expect(g.attnQueries == mix.queries, "visit \(w.visit): queries") }
            #expect(names(g.ffnMix) == w.ffn_mix, "visit \(w.visit): FFN mix")
            #expect(names(g.messages) == w.messages?.states, "visit \(w.visit): messages")
        }
        #expect(got.outputMix.map(\.description) == want.output_mix)
    }
}
