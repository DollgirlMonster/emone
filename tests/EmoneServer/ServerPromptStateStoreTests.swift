import Foundation
import Testing

@testable import Emone
@testable import EmoneServerCore

@Suite("Server prompt state store")
struct ServerPromptStateStoreTests {
    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: true,
        templateSHA256: "template")

    @Test func diskSnapshotSurvivesStoreRecreation() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let entry = makeEntry(tokens: [1, 2])
        let snapshot = makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7]))
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0,
            diskDirectory: root,
            diskLimitBytes: 1_024)

        let writer = try ServerPromptStateStore(configuration: configuration)
        let saved = await writer.save(entry: entry, snapshot: snapshot)
        #expect(saved.diskError == nil)
        #expect(saved.diskBytes == snapshot.payload.count)
        let entryDirectory = root.appendingPathComponent(
            entry.id.uuidString.lowercased())
        #expect(permissions(of: root) & 0o077 == 0)
        #expect(permissions(of: entryDirectory) & 0o077 == 0)
        #expect(
            permissions(of: entryDirectory.appendingPathComponent("metadata.json"))
                & 0o077 == 0)
        #expect(
            permissions(of: entryDirectory.appendingPathComponent("state.bin"))
                & 0o077 == 0)

        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [entry])
        #expect(reader.loadEntries(domain: domain) == [entry])
        let restored = try reader.loadSnapshot(entryID: entry.id)
        #expect(restored.tier == "ssd")
        #expect(restored.snapshot == snapshot)
    }

    /// A reload (idle unload, restart) must bring back the turns a session
    /// cached at other reasoning levels, and nothing from another model that
    /// shares the directory.
    @Test func reloadKeepsEveryReasoningLevelOfThisModelOnly() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0,
            diskDirectory: root,
            diskLimitBytes: 1_024)
        let other = ServerPromptCacheDomain(
            modelID: "other-model",
            sourceSnapshotHash: "snapshot",
            runtimeProfileHash: "profile",
            maximumContext: 16_384,
            kvStorage: "fp16",
            fp16RingEnabled: true,
            templateSHA256: "template")
        let loaded = makeEntry(tokens: [1, 2])
        let medium = makeEntry(tokens: [3, 4], domain: domain.atReasoningLevel("medium"))
        let foreign = makeEntry(tokens: [5, 6], domain: other)
        let writer = try ServerPromptStateStore(configuration: configuration)
        for entry in [loaded, medium, foreign] {
            _ = await writer.save(
                entry: entry,
                snapshot: makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7])))
        }

        let reader = try ServerPromptStateStore(configuration: configuration)
        let found = reader.loadEntries(domain: domain)
        #expect(Set(found.map(\.id)) == [loaded.id, medium.id])
        #expect(found.first { $0.id == medium.id }?.domain.reasoningLevel == "medium")
    }

    @Test func memoryLRUEvictsOldestUnbackedSnapshot() async throws {
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 10,
                diskDirectory: nil,
                diskLimitBytes: 0))
        let first = makeEntry(tokens: [1])
        let second = makeEntry(tokens: [2])
        let firstSnapshot = makeSnapshot(position: 1, payload: Data(repeating: 1, count: 6))
        let secondSnapshot = makeSnapshot(position: 1, payload: Data(repeating: 2, count: 6))

        _ = await store.save(entry: first, snapshot: firstSnapshot)
        let saved = await store.save(entry: second, snapshot: secondSnapshot)

        #expect(saved.unbackedEntryIDs.contains(first.id))
        #expect(!store.contains(first.id))
        #expect(store.contains(second.id))
        #expect(try store.loadSnapshot(entryID: second.id).snapshot == secondSnapshot)
    }

    @Test func diskLRUEvictsOldestUnbackedSnapshot() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 0,
                diskDirectory: root,
                diskLimitBytes: 10))
        let first = makeEntry(tokens: [1])
        let second = makeEntry(tokens: [2])

        _ = await store.save(
            entry: first,
            snapshot: makeSnapshot(
                position: 1,
                payload: Data(repeating: 1, count: 6)))
        let saved = await store.save(
            entry: second,
            snapshot: makeSnapshot(
                position: 1,
                payload: Data(repeating: 2, count: 6)))

        #expect(saved.unbackedEntryIDs.contains(first.id))
        #expect(!store.contains(first.id))
        #expect(store.contains(second.id))
        #expect(saved.diskBytes == 6)
    }

    @Test func corruptDiskPayloadFailsClosedAndIsRemoved() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let entry = makeEntry(tokens: [1, 2])
        let snapshot = makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7]))
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0,
            diskDirectory: root,
            diskLimitBytes: 1_024)
        let writer = try ServerPromptStateStore(configuration: configuration)
        _ = await writer.save(entry: entry, snapshot: snapshot)
        let payload =
            root
            .appendingPathComponent(entry.id.uuidString.lowercased())
            .appendingPathComponent("state.bin")
        try Data([9, 2, 3, 4, 5, 6, 7]).write(to: payload)

        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [entry])
        #expect(throws: ServerPromptStateStoreError.self) {
            try reader.loadSnapshot(entryID: entry.id)
        }
        #expect(
            !FileManager.default.fileExists(
                atPath: payload.deletingLastPathComponent().path))
    }

    @Test func idleRAMCopiesExpireToTheirSSDCopyAndComeBack() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 1_024,
                diskDirectory: root,
                diskLimitBytes: 1_024,
                memoryTTLSeconds: 60))
        let entry = makeEntry(tokens: [1, 2])
        _ = await store.save(
            entry: entry,
            snapshot: makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7])))
        #expect(store.hasMemoryCopy(entry.id))

        // Not yet idle long enough.
        #expect(store.expireIdleMemory(now: .now + .seconds(30)).isEmpty)
        #expect(store.hasMemoryCopy(entry.id))

        #expect(store.expireIdleMemory(now: .now + .seconds(61)) == [entry.id])
        #expect(!store.hasMemoryCopy(entry.id))
        #expect(store.contains(entry.id))

        // The SSD copy restores and is promoted back to RAM.
        let loaded = try store.loadSnapshot(entryID: entry.id)
        #expect(loaded.tier == "ssd")
        #expect(store.hasMemoryCopy(entry.id))
    }

    @Test func aRAMOnlySnapshotNeverExpires() async throws {
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 1_024,
                diskDirectory: nil,
                diskLimitBytes: 0,
                memoryTTLSeconds: 1))
        let entry = makeEntry(tokens: [1, 2])
        _ = await store.save(
            entry: entry,
            snapshot: makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7])))
        // Dropping the only copy would lose the entry, so it stays.
        #expect(store.expireIdleMemory(now: .now + .seconds(3_600)).isEmpty)
        #expect(store.hasMemoryCopy(entry.id))
        #expect(!store.persistsToDisk)
    }

    private func makeEntry(
        tokens: [Int32], domain: ServerPromptCacheDomain? = nil
    ) -> ServerPromptCacheEntry {
        ServerPromptCacheEntry(
            id: UUID(),
            domain: domain ?? self.domain,
            inputMessages: [GFTokenizer.Message(role: .user, content: "prompt")],
            tools: [],
            assistantTurn: CachedAssistantTurn(
                message: GFTokenizer.Message(role: .assistant, content: "answer"),
                rawStopReason: .endOfTurn),
            kvBackedTokenIDs: tokens,
            uncommittedBoundaryTokenIDs: [99],
            kvPosition: tokens.count)
    }

    private func makeSnapshot(position: Int, payload: Data) -> InferenceStateSnapshot {
        InferenceStateSnapshot(
            descriptor: InferenceStateSnapshotDescriptor(
                position: position,
                kvSegmentLengths: [payload.count - 3],
                gdnSegmentLengths: [3],
                payloadBytes: payload.count),
            payload: payload)
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("emone-prompt-cache-tests-\(UUID().uuidString)")
    }

    private func permissions(of url: URL) -> Int {
        let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
        return attributes?[.posixPermissions] as? Int ?? 0o777
    }
}
