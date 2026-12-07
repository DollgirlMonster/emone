import Foundation

/// The packed layout of a `[n, k]` bf16 weight for the skinny product's
/// packed variants (`dflash_skinny_variant` with PACKED in the speculative
/// shader module).
///
/// In a 32-wide step of K, a lane of the skinny product loads eight
/// consecutive values of one weight row into each A fragment: row
/// `8 f + fragmentRow(lane)`, columns `4 * fragmentColumn(lane) ..< + 8` of the
/// step. Row-major, those are 16-byte pieces of eight rows, `k * 2` bytes
/// apart. Packed, each (8-row slice, step) is one 512-byte run holding the 32
/// lanes' pieces in lane order, and a slice's steps follow one another, so a
/// simdgroup's load reads 512 contiguous bytes and its next step the next
/// 512. A lane gets the same eight values either way.
public enum DFlashSkinnyLayout {
    /// The row of an 8 x 8 simdgroup fragment that `lane` holds: its two
    /// elements are (row, column) and (row, column + 1).
    static func fragmentRow(lane: Int) -> Int {
        ((lane / 4) & 4) + (lane / 2) % 4
    }

    /// The first column of an 8 x 8 simdgroup fragment that `lane` holds.
    static func fragmentColumn(lane: Int) -> Int {
        ((lane / 4) & 2) * 2 + (lane % 2) * 2
    }

    /// Whether a `[n, k]` weight packs: whole 8-row slices and 32-wide steps.
    public static func accepts(n: Int, k: Int) -> Bool {
        n > 0 && k > 0 && n % 8 == 0 && k % 32 == 0
    }

    /// Where row `row`, column `column` of a `[n, k]` weight lands, in
    /// values from the start of the packed buffer.
    static func packedIndex(row: Int, column: Int, k: Int) -> Int {
        let slice = row / 8
        let step = column / 32
        let within = column % 32
        let fragmentRow = row % 8
        // Within a step, column 4 * c + j (c = fragment column 0, 2, 4, 6;
        // j = 0 ..< 8) is lane (row, c)'s value j.
        let fragmentColumn = within / 8 * 2
        let lane = lanes[fragmentRow * 8 + fragmentColumn]
        return ((slice * (k / 32) + step) * 32 + lane) * 8 + within % 8
    }

    /// The lane holding each (fragment row, fragment column), at
    /// `row * 8 + column` for the even columns.
    private static let lanes: [Int] = {
        var table = [Int](repeating: -1, count: 64)
        for lane in 0..<32 {
            table[fragmentRow(lane: lane) * 8 + fragmentColumn(lane: lane)] = lane
        }
        return table
    }()

    /// `bits` (`[n, k]` row-major bf16) into `packed` (as many values) in the
    /// packed layout.
    public static func pack(
        _ bits: UnsafePointer<UInt16>, n: Int, k: Int, into packed: UnsafeMutablePointer<UInt16>
    ) {
        precondition(accepts(n: n, k: k), "packing \(n) x \(k)")
        let steps = k / 32
        for slice in 0..<(n / 8) {
            for step in 0..<steps {
                let run = packed + (slice * steps + step) * 256
                for lane in 0..<32 {
                    let row = slice * 8 + fragmentRow(lane: lane)
                    let source = bits + row * k + step * 32 + 4 * fragmentColumn(lane: lane)
                    (run + lane * 8).update(from: source, count: 8)
                }
            }
        }
    }
}
