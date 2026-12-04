import Foundation
import Metal
import Testing

@testable import Emone

/// Holds `Inkling2Snapshot` to `Inkling2Fixtures/snapshot/`, the converter's
/// output for the synthetic checkpoint (`benchmark/inkling2_snapshot_fixtures.py`),
/// and to `forward.json`, the numpy forward run on it. Loads no model.
@Suite struct Inkling2SnapshotTests {

    static func fixtureRoot() throws -> URL {
        try #require(Bundle.module.url(forResource: "snapshot", withExtension: nil, subdirectory: "Inkling2Fixtures"))
    }

    struct Forward: Decodable {
        struct Step: Decodable {
            var token: Int
            var logits: [Float]
            var states: [String: [Float]]
        }
        var tokens: [Int]
        var steps: [Step]
    }

    static func forward() throws -> Forward {
        let url = try #require(Bundle.module.url(forResource: "forward", withExtension: "json", subdirectory: "Inkling2Fixtures"))
        return try JSONDecoder().decode(Forward.self, from: Data(contentsOf: url))
    }

    /// A writable copy of the fixture snapshot, for the tests that break it.
    static func copy() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling2-snapshot-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: fixtureRoot(), to: dir)
        return dir
    }

    static func editManifest(_ root: URL, _ edit: (inout [String: Any]) throws -> Void) throws {
        let url = root.appendingPathComponent("inkling2.json")
        var doc = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        try edit(&doc)
        try JSONSerialization.data(withJSONObject: doc).write(to: url)
    }

    static func refuses(_ root: URL, verify: Inkling2Snapshot.Verification = .sizes, mentioning: String) {
        do {
            _ = try Inkling2Snapshot(root: root, verify: verify)
            Issue.record("opened a broken snapshot; expected a refusal mentioning \(mentioning)")
        } catch let error as Inkling2Snapshot.Invalid {
            #expect(error.reason.contains(mentioning), "\(error.reason)")
        } catch {
            Issue.record("unexpected error \(error)")
        }
    }

    @Test func opensTheFixtureAndVerifiesItsHashes() throws {
        let s = try Inkling2Snapshot(root: Self.fixtureRoot(), verify: .hashes)
        #expect(s.config.hidden == 64 && s.config.layers == 24 && s.config.vocabUnpadded == 37)
        #expect(s.fileNames.count == 25 && s.fileNames.first == "globals.safetensors")
        #expect(s.tensors.count == 792)
        let embed = try s.tensor("embed")
        #expect(embed.dtype == "BF16" && embed.shape == [40, 64] && embed.length == 40 * 64 * 2)
        #expect(s.tensors.values.allSatisfy { $0.offset % Inkling2Snapshot.alignment == 0 })
        #expect(try s.floats("embed_norm").count == 64)
    }

    /// The normalized embedding of each token, from the snapshot's own bytes,
    /// matches the numpy forward's: the BF16 widening, the row and the norm.
    @Test func embeddingRowsMatchTheNumpyForward() throws {
        let s = try Inkling2Snapshot(root: Self.fixtureRoot())
        let weight = try s.floats("embed_norm")
        for step in try Self.forward().steps {
            let x = try s.row("embed", step.token).map(Double.init)
            let scale = 1 / (x.map { $0 * $0 }.reduce(0, +) / Double(x.count) + s.config.rmsEps).squareRoot()
            let got = zip(x, weight).map { Float($0 * scale * Double($1)) }
            let want = try #require(step.states["embed"])
            for (g, w) in zip(got, want) {
                #expect(abs(g - w) <= 1e-5 * max(1, abs(w)), "token \(step.token): \(g) vs \(w)")
            }
        }
        #expect(throws: Inkling2Snapshot.Invalid.self) { try s.row("embed", 40) }
        #expect(throws: Inkling2Snapshot.Invalid.self) { try s.row("layers.0.experts.w13", 0) }
    }

    @Test func refusesATruncatedFile() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("layer-03.safetensors")
        let handle = try FileHandle(forWritingTo: url)
        let size = try handle.seekToEnd()
        try handle.truncate(atOffset: size - 16)
        try handle.close()
        Self.refuses(root, mentioning: "layer-03.safetensors is")
    }

    /// A changed byte keeps the size: only `.hashes` sees it.
    @Test func refusesAChangedByteOnlyWhenHashing() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("layer-07.safetensors")
        var data = try Data(contentsOf: url)
        data[data.count - 1] ^= 0x5A
        try data.write(to: url)
        _ = try Inkling2Snapshot(root: root, verify: .sizes)
        Self.refuses(root, verify: .hashes, mentioning: "SHA-256")
    }

    @Test func refusesAManifestThatDisagreesWithTheFiles() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.editManifest(root) { doc in
            var tensors = try #require(doc["tensors"] as? [String: Any])
            var entry = try #require(tensors["norm"] as? [String: Any])
            entry["shape"] = [32]
            tensors["norm"] = entry
            doc["tensors"] = tensors
        }
        Self.refuses(root, mentioning: "norm: the files and inkling2.json disagree")
    }

    @Test func refusesATensorTheManifestDoesNotName() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.editManifest(root) { doc in
            var tensors = try #require(doc["tensors"] as? [String: Any])
            tensors["norm"] = nil
            doc["tensors"] = tensors
        }
        Self.refuses(root, mentioning: "not in inkling2.json: norm")
    }

    @Test func refusesAnotherFormatOrVersion() throws {
        for (key, value) in [("format", "inkling2-snapshot-x" as Any), ("version", 2 as Any)] {
            let root = try Self.copy()
            defer { try? FileManager.default.removeItem(at: root) }
            try Self.editManifest(root) { $0[key] = value }
            Self.refuses(root, mentioning: "not inkling2-snapshot v1")
        }
    }

    /// A manifest file name must not reach outside the snapshot.
    @Test func refusesAFileNameWithAPath() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.editManifest(root) { doc in
            var files = try #require(doc["files"] as? [String: Any])
            files["../globals.safetensors"] = files["globals.safetensors"]
            doc["files"] = files
        }
        Self.refuses(root, mentioning: "file name ../globals.safetensors")
    }

    @Test func refusesAMissingManifest() throws {
        let root = try Self.copy()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.removeItem(at: root.appendingPathComponent("inkling2.json"))
        Self.refuses(root, mentioning: "no inkling2.json")
    }

    /// Each tensor's Metal binding reads the same bytes as the CPU mapping.
    @Test func metalBindingsAliasTheFiles() throws {
        let s = try Inkling2Snapshot(root: Self.fixtureRoot())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let buffers = try Inkling2SnapshotBuffers(s, device: device)
        for name in ["embed", "norm", "layers.0.experts.w13", "layers.23.experts.w2_scale", "layers.11.attn.wq"] {
            let (buffer, offset) = try buffers.binding(name)
            let want = try s.bytes(name)
            #expect(offset + want.count <= buffer.length, "\(name)")
            let got = UnsafeRawBufferPointer(start: buffer.contents().advanced(by: offset), count: want.count)
            #expect(got.elementsEqual(want), "\(name)")
        }
    }
}
