import Foundation
import XCTest

@testable import Emone
@testable import EmoneCLICore

/// The DFlash acceptance tool's pure pieces: arguments, prompt splitting, the
/// greedy acceptance walk, and the CPU drafter's masking on a tiny synthetic
/// drafter. None of this loads a model.
final class DFlashAcceptCommandTests: XCTestCase {
    func testParsesAndRequiresModelDrafterPrompts() {
        let o = DFlashAcceptCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--max-new", "128", "--raw",
            "--thinking", "on",
        ])
        XCTAssertEqual(o?.maxNew, 128)
        XCTAssertEqual(o?.raw, true)
        XCTAssertEqual(o?.thinking, "on")
        XCTAssertEqual(o?.policies, [], "default: the drafter's own block")
        XCTAssertEqual(
            DFlashAcceptCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--verify-rows", "4,8,16",
            ])?.policies, [.block(4), .block(8), .block(16)])
        let costed = DFlashAcceptCommand.parse([
            "--model", "m", "--drafter", "d", "--prompts", "p", "--policies", "trunc:6,evict",
            "--cost", "16:98,1:15", "--decode-ms", "15", "--draft-ms", "3",
        ])
        XCTAssertEqual(costed?.policies, [.trunc(6), .evict])
        XCTAssertEqual(costed?.cost?.points.map { $0.rows }, [1, 16])
        XCTAssertEqual(costed?.draftMs, 3)
        XCTAssertNil(
            DFlashAcceptCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--policies", "evict",
            ]), "evict chooses by cost, so it needs one")
        XCTAssertNil(
            DFlashAcceptCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--cost", "1:15,16:98",
            ]), "a cost table is compared with a decode step")
        XCTAssertNil(
            DFlashAcceptCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--verify-rows", "1",
            ]), "a block needs at least one drafted token")
        XCTAssertNil(DFlashAcceptCommand.parse(["--model", "m", "--drafter", "d"]))
        XCTAssertNil(
            DFlashAcceptCommand.parse([
                "--model", "m", "--drafter", "d", "--prompts", "p", "--thinking", "maybe",
            ]))
    }

    func testSplitsPromptsOnDashLines() {
        let text = "first\nline two\n---\n\n---\nsecond\n --- \nthird"
        XCTAssertEqual(
            DFlashAcceptCommand.splitPrompts(text), ["first\nline two", "second", "third"])
    }

    /// The walk follows `dflash_generate` at temperature 0: a pass commits the
    /// matching prefix of the drafts plus the bonus token, and the drafter's
    /// context grows by exactly the committed positions.
    func testSimulateCommitsAcceptedPlusBonus() {
        let block = 4
        let truth: [Int32] = Array(0..<20)
        var committed: [Range<Int>] = []
        // Draft 3 tokens; get the first `k` right, where k cycles 3, 0, 1.
        var call = 0
        let produced = DFlashAcceptCommand.simulate(
            truth: truth, promptCount: 5, block: block,
            draft: { start in
                defer { call += 1 }
                let right = [3, 0, 1][call % 3]
                return (0..<(block - 1)).map { i in
                    i < right ? truth[start + 1 + i] : -1
                }
            },
            commit: { committed.append($0) })
        // start 5: 3 right -> 4; start 9: 0 -> 1; start 10: 1 -> 2; start 12: 3 -> 4;
        // start 16: 0 -> 1 (16 + 4 <= 20); start 17: 17 + 4 > 20, stop.
        XCTAssertEqual(produced, [4, 1, 2, 4, 1])
        XCTAssertEqual(committed, [5..<9, 9..<10, 10..<12, 12..<16, 16..<17])
    }

    // MARK: - Policies

    func testParsesPolicyLists() {
        XCTAssertEqual(
            DFlashPolicy.parseList("block:8,trunc:6,evict"), [.block(8), .trunc(6), .evict])
        XCTAssertNil(DFlashPolicy.parseList("block:1"))
        XCTAssertNil(DFlashPolicy.parseList("trunc"))
        XCTAssertNil(DFlashPolicy.parseList("greedy:4"))
        XCTAssertEqual(DFlashPolicy.evict.description, "evict")
        XCTAssertFalse(DFlashPolicy.block(8).draftsFullBlock)
        XCTAssertTrue(DFlashPolicy.trunc(8).draftsFullBlock)
    }

    func testCostTableInterpolatesAndExtends() throws {
        let table = try XCTUnwrap(VerifyCostTable("1:15,4:30,16:90"))
        XCTAssertEqual(table.ms(rows: 1), 15, accuracy: 1e-9)
        XCTAssertEqual(table.ms(rows: 2), 20, accuracy: 1e-9)
        XCTAssertEqual(table.ms(rows: 4), 30, accuracy: 1e-9)
        XCTAssertEqual(table.ms(rows: 10), 60, accuracy: 1e-9)
        XCTAssertEqual(table.ms(rows: 20), 110, accuracy: 1e-9, "past the end: the last slope")
        XCTAssertNil(VerifyCostTable("4:30"), "one point is not a curve")
        XCTAssertNil(VerifyCostTable("4:30,4:31"))
        XCTAssertNil(VerifyCostTable("0:1,4:30"))
    }

    /// Expected tokens per pass is the bonus token plus the chance of reaching
    /// each draft: 1 + p0 + p0 p1 + ...
    func testExpectedProducedIsTheReachSum() {
        let probs: [Float] = [0.5, 0.5, 0.5]
        XCTAssertEqual(DFlashPolicy.expectedProduced(probs: probs, rows: 1), 1, accuracy: 1e-9)
        XCTAssertEqual(DFlashPolicy.expectedProduced(probs: probs, rows: 2), 1.5, accuracy: 1e-9)
        XCTAssertEqual(
            DFlashPolicy.expectedProduced(probs: probs, rows: 4), 1.875, accuracy: 1e-9)
        XCTAssertEqual(
            DFlashPolicy.expectedProduced(probs: probs, rows: 9), 1.875, accuracy: 1e-9,
            "no more drafts than the drafter made")
    }

    /// Confident drafts buy a long verify; doubtful ones fall back to decode.
    func testEvictPicksTheBestRate() throws {
        let cost = try XCTUnwrap(VerifyCostTable("1:15,2:20,16:90"))
        let sure = [Float](repeating: 0.99, count: 15)
        XCTAssertEqual(
            DFlashPolicy.evictRows(probs: sure, maxRows: 16, cost: cost, decodeMs: 15), 16)
        let unsure = [Float](repeating: 0.05, count: 15)
        XCTAssertEqual(
            DFlashPolicy.evictRows(probs: unsure, maxRows: 16, cost: cost, decodeMs: 15), 1)
        // 1.9 tokens for 20 ms beats 1 for 15, and nothing longer pays.
        let one = [Float(0.9)] + [Float](repeating: 0.01, count: 14)
        XCTAssertEqual(
            DFlashPolicy.evictRows(probs: one, maxRows: 16, cost: cost, decodeMs: 15), 2)
    }

    func testCalibrationBinsByProbability() {
        var calibration = DraftCalibration()
        calibration.record(prob: 0.95, matched: true)
        calibration.record(prob: 0.91, matched: false)
        calibration.record(prob: 0.15, matched: false)
        calibration.record(prob: 1.0, matched: true)
        XCTAssertEqual(calibration.counts[9], 3, "1.0 lands in the top bin")
        XCTAssertEqual(calibration.hits[9], 2)
        XCTAssertEqual(calibration.counts[1], 1)
        XCTAssertEqual(calibration.lines.count, 2)
        var other = DraftCalibration()
        other.merge(calibration)
        XCTAssertEqual(other.counts, calibration.counts)
    }

    // MARK: - Tiny drafter

    /// Writes a tiny drafter (hidden 8, two heads over one KV head of width
    /// 4, two layers, two target layers) with seeded weights.
    private func tinyDrafter(layerTypes: [String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dflash-tiny-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 12,
            "rms_norm_eps": 1e-6, "rope_theta": 10_000.0, "layer_types": layerTypes,
            "sliding_window": 64,
            "dflash_config": [
                "target_layer_ids": [0, 1], "mask_token_id": 7, "block_size": 4,
            ],
        ]
        try JSONSerialization.data(withJSONObject: config).write(
            to: dir.appendingPathComponent("config.json"))
        var shapes: [(String, [Int])] = [
            ("fc.weight", [8, 16]), ("hidden_norm.weight", [8]), ("norm.weight", [8]),
        ]
        for l in 0..<2 {
            let p = "layers.\(l)."
            shapes += [
                (p + "input_layernorm.weight", [8]), (p + "post_attention_layernorm.weight", [8]),
                (p + "self_attn.q_proj.weight", [8, 8]), (p + "self_attn.k_proj.weight", [4, 8]),
                (p + "self_attn.v_proj.weight", [4, 8]), (p + "self_attn.o_proj.weight", [8, 8]),
                (p + "self_attn.q_norm.weight", [4]), (p + "self_attn.k_norm.weight", [4]),
                (p + "mlp.gate_proj.weight", [12, 8]), (p + "mlp.up_proj.weight", [12, 8]),
                (p + "mlp.down_proj.weight", [8, 12]),
            ]
        }
        var state: UInt64 = 42
        func next() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int64(bitPattern: state >> 11) % 2_000) / 2_000 - 0.5
        }
        var header: [String: Any] = [:]
        var payload = Data()
        for (name, shape) in shapes {
            let count = shape.reduce(1, *)
            let isNorm = name.hasSuffix("norm.weight")
            let values: [Float] = (0..<count).map { _ in isNorm ? 1 + next() * 0.2 : next() }
            header[name] = [
                "dtype": "F32", "shape": shape,
                "data_offsets": [payload.count, payload.count + count * 4],
            ]
            values.withUnsafeBytes { payload.append(contentsOf: $0) }
        }
        var json = try JSONSerialization.data(withJSONObject: header)
        while json.count % 8 != 0 { json.append(UInt8(ascii: " ")) }
        var file = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(payload)
        try file.write(to: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    private func rows(_ count: Int, width: Int, seed: Float) -> [[Float]] {
        (0..<count).map { r in (0..<width).map { sin(Float(r * width + $0) * 0.37 + seed) } }
    }

    func testReadsTheTinyConfig() throws {
        let dir = try tinyDrafter(layerTypes: ["sliding_attention", "full_attention"])
        let drafter = try DFlashDrafterCPU(directory: dir)
        XCTAssertEqual(drafter.config.causal, [true, false])
        XCTAssertEqual(drafter.config.window, [64, nil])
        XCTAssertEqual(drafter.config.maskTokenID, 7)
        XCTAssertEqual(drafter.config.targetLayerIDs, [0, 1])
    }

    /// With every layer causal, a block row cannot see later rows; a full
    /// (non-causal) layer lets it. Context rows are seen either way.
    func testBlockRowsSeeLaterRowsOnlyThroughAFullLayer() throws {
        let context = rows(5, width: 16, seed: 0.1)
        let block = rows(4, width: 8, seed: 0.9)
        var changedLast = block
        changedLast[3] = changedLast[3].map { $0 + 1 }

        let causal = try DFlashDrafterCPU(
            directory: tinyDrafter(layerTypes: ["sliding_attention", "sliding_attention"]))
        causal.appendContext(context)
        let a = causal.draft(block)
        let b = causal.draft(changedLast)
        XCTAssertEqual(a.count, 3)
        XCTAssertEqual(a[0], b[0], "row 1 must not see row 3 when every layer is causal")
        XCTAssertEqual(a[1], b[1])
        XCTAssertNotEqual(a[2], b[2])
        XCTAssertEqual(causal.contextCount, 5, "drafting never grows the context")

        let mixed = try DFlashDrafterCPU(
            directory: tinyDrafter(layerTypes: ["sliding_attention", "full_attention"]))
        mixed.appendContext(context)
        XCTAssertNotEqual(
            mixed.draft(block)[0], mixed.draft(changedLast)[0],
            "a full layer lets row 1 see row 3")

        // Different context changes the draft: the context is attended.
        let other = try DFlashDrafterCPU(
            directory: tinyDrafter(layerTypes: ["sliding_attention", "full_attention"]))
        other.appendContext(rows(5, width: 16, seed: 2.5))
        XCTAssertNotEqual(mixed.draft(block)[0], other.draft(block)[0])
        XCTAssertTrue(a.allSatisfy { $0.allSatisfy(\.isFinite) })
    }

    /// Appending context in pieces is the same as appending it at once: the
    /// walk commits a few positions per pass.
    func testContextInPiecesMatchesAtOnce() throws {
        let dir = try tinyDrafter(layerTypes: ["sliding_attention", "full_attention"])
        let context = rows(7, width: 16, seed: 0.3)
        let block = rows(4, width: 8, seed: 1.7)
        let whole = try DFlashDrafterCPU(directory: dir)
        whole.appendContext(context)
        let pieces = try DFlashDrafterCPU(directory: dir)
        pieces.appendContext(Array(context[0..<3]))
        pieces.appendContext(Array(context[3..<4]))
        pieces.appendContext(Array(context[4..<7]))
        let x = whole.draft(block)
        let y = pieces.draft(block)
        for (r, s) in zip(x, y) {
            for (u, v) in zip(r, s) { XCTAssertEqual(u, v, accuracy: 1e-5) }
        }
    }
}
