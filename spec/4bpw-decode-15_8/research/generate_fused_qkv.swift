import Foundation

// Generate the product K4 QKV kernel by changing only the exact production
// kernel's projection routing and arguments. Re-run after edits to that source
// kernel, then review the generated diff before accepting it.
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
func read(_ path: String) throws -> String {
    try String(contentsOfFile: repo + "/" + path, encoding: .utf8)
}
func require(_ condition: Bool, _ message: String) {
    guard condition else { fputs("FAIL \(message)\n", stderr); exit(1) }
}
func extract(_ source: String, _ name: String) -> String {
    guard let range = source.range(of: "kernel void " + name + "(") else {
        fatalError("missing source kernel \(name)")
    }
    let brace = source[range.lowerBound...].firstIndex(of: "{")!
    var depth = 0
    var end = brace
    for index in source[brace...].indices {
        if source[index] == "{" { depth += 1 }
        if source[index] == "}" {
            depth -= 1
            if depth == 0 { end = source.index(after: index); break }
        }
    }
    return String(source[range.lowerBound..<end])
}

let source = try read("crates/kernels/src/linear_repacked.metal")
let base = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
var kernel = extract(source, base)
kernel = kernel.replacingOccurrences(of: "kernel void " + base + "(", with: "kernel void linear_gemv_ishizuki_k4_fused_qkv_exact(")
for (old, new) in [
    ("const device ushort *packed [[buffer(0)]],", "const device ushort *packed_q [[buffer(0)]],\n    const device ushort *packed_k [[buffer(1)]],\n    const device ushort *packed_v [[buffer(2)]],"),
    ("const device half *x [[buffer(1)]],", "const device half *x_q [[buffer(3)]],\n    const device half *x_k [[buffer(4)]],\n    const device half *x_v [[buffer(5)]],"),
    ("device float *y [[buffer(2)]],", "device float *y_q [[buffer(6)]],\n    device float *y_k [[buffer(7)]],\n    device float *y_v [[buffer(8)]],"),
    ("constant const uint *shape [[buffer(3)]],", "constant const uint *shape [[buffer(9)]],"),
] {
    require(kernel.contains(old), "source argument changed: \(old)")
    kernel = kernel.replacingOccurrences(of: old, with: new)
}
for line in [
    "    const uint K = shape[0];\n",
    "    const uint N = shape[1];\n",
    "    const uint tiles_n = N / 16u;\n",
    "    const uint tiles_k = K / 16u;\n",
] {
    require(kernel.contains(line), "source shape declaration changed: \(line)")
    kernel = kernel.replacingOccurrences(of: line, with: "")
}
let routing = """
    const uint q_tiles = shape[1] / 16u;
    const uint k_tiles = shape[3] / 16u;
    const uint projection = tgid < q_tiles ? 0u : (tgid < q_tiles + k_tiles ? 1u : 2u);
    const uint local_tgid = projection == 0u ? tgid : (projection == 1u ? tgid - q_tiles : tgid - q_tiles - k_tiles);
    const uint K = shape[projection * 2u];
    const uint N = shape[projection * 2u + 1u];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    const device ushort *packed = projection == 0u ? packed_q : (projection == 1u ? packed_k : packed_v);
    const device half *x = projection == 0u ? x_q : (projection == 1u ? x_k : x_v);
    device float *y = projection == 0u ? y_q : (projection == 1u ? y_k : y_v);
    """
let end = "uint ntg [[threadgroups_per_grid]]) {"
require(kernel.contains(end), "kernel argument end changed")
kernel = kernel.replacingOccurrences(of: end, with: end + "\n" + routing)
let loop = "for (uint tn = tgid; tn < tiles_n; tn += ntg)"
require(kernel.contains(loop), "source output-tile loop changed")
kernel = kernel.replacingOccurrences(of: loop, with: "for (uint tn = local_tgid; tn < tiles_n; tn += ntg)")
print(kernel)
