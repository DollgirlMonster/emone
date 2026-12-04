import CryptoKit
import Foundation
import Metal

/// An Inkling 2 snapshot as `tools/prepare_inkling2.py` writes it: one
/// safetensors file per layer plus `globals.safetensors`, `inkling2.json`
/// naming every tensor and every file's size and SHA-256, and the source
/// `config.json`. This is the install: Inkling 2 stays resident, so there is no
/// `.gturbo` pack (see `docs/handover-inkling.md`, 2026-12-04).
///
/// Opening checks everything that is cheap to check: the manifest's format
/// and version, the config, each file's size, that each file's tensors are
/// the ones the manifest names with the same dtype and shape, that each
/// tensor's byte count is its shape's, and that each tensor starts 16-byte
/// aligned (Metal binds buffers at those offsets). Hashing 19 GB is not cheap,
/// so it is asked for with `.hashes`. Mirrors `benchmark/inkling2_forward.py`,
/// `Snapshot`, which checks the same things but the hashes and alignment.
struct Inkling2Snapshot: Sendable {

    struct Invalid: Error, CustomStringConvertible, Equatable {
        var reason: String
        var description: String { "not a usable Inkling 2 snapshot: \(reason)" }
    }

    enum Verification: Sendable {
        /// Sizes, headers and the manifest: milliseconds.
        case sizes
        /// Also every file's SHA-256 against the manifest: a full read.
        case hashes
    }

    struct Tensor: Equatable, Sendable {
        /// Index into `fileNames` and `files`.
        var file: Int
        var dtype: String
        var shape: [Int]
        /// Offset from the start of the file's payload, which is where its
        /// Metal buffer starts.
        var offset: Int
        var length: Int
    }

    static let format = "inkling2-snapshot"
    static let version = 1
    /// Bytes per element of each dtype the converter writes.
    static let itemSize: [String: Int] = ["BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1]
    static let alignment = 16

    let root: URL
    let config: Inkling2Config
    let fileNames: [String]
    let files: [SafeTensorsFile]
    let tensors: [String: Tensor]

    private struct Manifest: Decodable {
        struct File: Decodable {
            var size: Int
            var sha256: String
        }
        struct Entry: Decodable {
            var file: String
            var dtype: String
            var shape: [Int]
        }
        var format: String
        var version: Int
        var files: [String: File]
        var tensors: [String: Entry]
    }

    init(root: URL, verify: Verification = .sizes) throws {
        self.root = root
        let manifest = try Self.readManifest(root)
        config = try Inkling2Config.load(root.appendingPathComponent("config.json"))

        let listed = manifest.files.sorted { $0.key < $1.key }
        guard !listed.isEmpty else { throw Invalid(reason: "inkling2.json lists no files") }
        var opened: [SafeTensorsFile] = []
        for (name, want) in listed {
            // A file name is one path component: the manifest must not reach
            // outside the snapshot directory.
            guard !name.isEmpty, !name.contains("/"), name != ".", name != ".." else {
                throw Invalid(reason: "file name \(name)")
            }
            let url = root.appendingPathComponent(name)
            let size = try Self.regularFileSize(url)
            guard size == want.size else {
                throw Invalid(reason: "\(name) is \(size) bytes, inkling2.json says \(want.size)")
            }
            if verify == .hashes {
                let got = try Self.sha256(url)
                guard got == want.sha256.lowercased() else {
                    throw Invalid(reason: "\(name) does not match its SHA-256 in inkling2.json")
                }
            }
            opened.append(try SafeTensorsFile(url: url))
        }
        let names = listed.map(\.key)
        fileNames = names
        files = opened
        tensors = try Self.index(manifest, names: names, files: opened)
    }

    private static func readManifest(_ root: URL) throws -> Manifest {
        let url = root.appendingPathComponent("inkling2.json")
        guard let data = try? Data(contentsOf: url) else {
            throw Invalid(reason: "no inkling2.json in \(root.path)")
        }
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: data)
        } catch {
            throw Invalid(reason: "inkling2.json: \(error)")
        }
        guard manifest.format == format, manifest.version == version else {
            throw Invalid(reason: "inkling2.json is \(manifest.format) v\(manifest.version), not \(format) v\(version)")
        }
        return manifest
    }

    /// Every tensor of every file, held to the manifest in both directions.
    private static func index(
        _ manifest: Manifest, names: [String], files: [SafeTensorsFile]
    ) throws -> [String: Tensor] {
        var found: [String: Tensor] = [:]
        for (i, file) in files.enumerated() {
            guard file.payloadOffset % alignment == 0 else {
                throw Invalid(reason: "\(names[i]): data starts at \(file.payloadOffset), not \(alignment)-aligned")
            }
            for (name, entry) in file.entries {
                guard let size = itemSize[entry.dtype] else {
                    throw Invalid(reason: "\(names[i]): \(name) has dtype \(entry.dtype)")
                }
                let (bytes, overflow) = entry.count.multipliedReportingOverflow(by: size)
                guard !overflow, entry.end - entry.start == bytes else {
                    throw Invalid(reason: "\(names[i]): \(name) has \(entry.end - entry.start) bytes for \(entry.dtype) \(entry.shape)")
                }
                guard entry.start % alignment == 0 else {
                    throw Invalid(reason: "\(names[i]): \(name) starts at \(entry.start), not \(alignment)-aligned")
                }
                guard found[name] == nil else {
                    throw Invalid(reason: "\(name) is in two files")
                }
                found[name] = Tensor(
                    file: i, dtype: entry.dtype, shape: entry.shape,
                    offset: entry.start, length: bytes)
            }
        }
        for (name, want) in manifest.tensors {
            guard let got = found[name], names[got.file] == want.file,
                got.dtype == want.dtype, got.shape == want.shape
            else {
                throw Invalid(reason: "\(name): the files and inkling2.json disagree")
            }
        }
        guard found.count == manifest.tensors.count else {
            let extra = found.keys.filter { manifest.tensors[$0] == nil }.sorted()
            throw Invalid(reason: "tensors not in inkling2.json: \(extra.prefix(5).joined(separator: ", "))")
        }
        return found
    }

    static func regularFileSize(_ url: URL) throws -> Int {
        var info = stat()
        guard lstat(url.path, &info) == 0 else {
            throw Invalid(reason: "\(url.lastPathComponent) is missing")
        }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw Invalid(reason: "\(url.lastPathComponent) is not a regular file")
        }
        return Int(info.st_size)
    }

    private static func sha256(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 64 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Reading

    func tensor(_ name: String) throws -> Tensor {
        guard let t = tensors[name] else { throw Invalid(reason: "no tensor named \(name)") }
        return t
    }

    /// The tensor's bytes, valid for the life of this snapshot.
    func bytes(_ name: String) throws -> UnsafeRawBufferPointer {
        try files[tensor(name).file].bytes(name)
    }

    /// A BF16 or F32 tensor widened to `Float`.
    func floats(_ name: String) throws -> [Float] {
        try files[tensor(name).file].floats(name)
    }

    /// One row of a 2-D BF16 or F32 tensor, widened, without touching the rest
    /// (the embedding is 900 MB of BF16).
    func row(_ name: String, _ i: Int) throws -> [Float] {
        let t = try tensor(name)
        guard t.shape.count == 2, (0..<t.shape[0]).contains(i) else {
            throw Invalid(reason: "\(name) \(t.shape) has no row \(i)")
        }
        let cols = t.shape[1]
        let raw = try bytes(name)
        switch t.dtype {
        case "BF16":
            let bits = raw.bindMemory(to: UInt16.self)
            return (0..<cols).map { Float(bitPattern: UInt32(bits[i * cols + $0]) << 16) }
        case "F32":
            let values = raw.bindMemory(to: Float.self)
            return Array(values[(i * cols)..<((i + 1) * cols)])
        default:
            throw Invalid(reason: "\(name) is \(t.dtype), not floating point")
        }
    }
}

/// The snapshot's files mapped once each into shared Metal buffers, so every
/// tensor is a (buffer, offset) pair with no copy. Each buffer starts at its
/// file's payload, so a tensor's offset is its `Inkling2Snapshot.Tensor.offset`.
final class Inkling2SnapshotBuffers {
    let snapshot: Inkling2Snapshot
    private let resident: [ResidentBuffer]

    init(_ snapshot: Inkling2Snapshot, device: MTLDevice) throws {
        self.snapshot = snapshot
        resident = try zip(snapshot.fileNames, snapshot.files).map { name, file in
            let url = snapshot.root.appendingPathComponent(name)
            let size = try Inkling2Snapshot.regularFileSize(url)
            return try ResidentBuffer(
                fileURL: url, fileOffset: UInt64(file.payloadOffset),
                residentSize: UInt64(size - file.payloadOffset), device: device)
        }
    }

    /// Where a tensor lives on the GPU.
    func binding(_ name: String) throws -> (buffer: MTLBuffer, offset: Int) {
        let t = try snapshot.tensor(name)
        return (resident[t.file].buffer, t.offset)
    }

    /// Bytes mapped, for reporting.
    var length: Int { resident.reduce(0) { $0 + $1.buffer.length } }
}
