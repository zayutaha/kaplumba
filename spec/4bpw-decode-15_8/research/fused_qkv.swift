import Foundation
import Metal
import Darwin

// Exact K4 Q/K/V one-dispatch feasibility screen. No TextModel is loaded.
setbuf(stdout, nil)
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let sabotage = ProcessInfo.processInfo.environment["KAPLUMBA_FUSED_QKV_SABOTAGE"] ?? ""
let home = ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory() + "/.kaplumba"
let lock = open(home + "/gpu.lock", O_CREAT | O_RDWR, 0o600)
guard lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0 else { exit(75) }
defer { _ = ftruncate(lock, 0); _ = flock(lock, LOCK_UN); close(lock) }
let owner = "4bpw fused QKV screen (pid \(getpid()))\n"
owner.withCString { _ = ftruncate(lock, 0); _ = pwrite(lock, $0, strlen($0), 0) }
func require(_ ok: Bool, _ message: String) { if !ok { FileHandle.standardError.write(Data(("FAIL " + message + "\n").utf8)); exit(1) } }
func read(_ path: String) throws -> String { try String(contentsOfFile: repo + "/" + path, encoding: .utf8) }
func extract(_ src: String, _ name: String) -> String {
    let start = src.range(of: "kernel void " + name + "(")!.lowerBound, brace = src[start...].firstIndex(of: "{")!
    var depth = 0, end = brace
    for i in src[brace...].indices { if src[i] == "{" { depth += 1 }; if src[i] == "}" { depth -= 1; if depth == 0 { end = src.index(after: i); break } } }
    return String(src[start..<end])
}
func median(_ a: [Double]) -> Double { let s = a.sorted(); return (s[(s.count - 1) / 2] + s[s.count / 2]) / 2 }
var seed: UInt64 = 0x7391cafef00d1234
func randomWord() -> UInt32 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return UInt32(truncatingIfNeeded: seed) }

let linear = try read("crates/kernels/src/linear.metal"), repacked = try read("crates/kernels/src/linear_repacked.metal"), algebra = try read("crates/kernels/src/crux3_decode_algebra.metal")
let source = linear + "\n" + repacked + "\n" + algebra
let baseName = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
var fused = extract(source, baseName).replacingOccurrences(of: "kernel void " + baseName + "(", with: "kernel void research_k4_fused_qkv(")
for (old, new) in [
    ("const device ushort *packed [[buffer(0)]],", "const device ushort *packed_q [[buffer(0)]],\n    const device ushort *packed_k [[buffer(1)]],\n    const device ushort *packed_v [[buffer(2)]],"),
    ("const device half *x [[buffer(1)]],", "const device half *x_q [[buffer(3)]],\n    const device half *x_k [[buffer(4)]],\n    const device half *x_v [[buffer(5)]],"),
    ("device float *y [[buffer(2)]],", "device float *y_q [[buffer(6)]],\n    device float *y_k [[buffer(7)]],\n    device float *y_v [[buffer(8)]],"),
    ("constant const uint *shape [[buffer(3)]],", "constant const uint *shape [[buffer(9)]],"),
] {
    require(fused.contains(old), "single-projection argument missing: \(old)")
    fused = fused.replacingOccurrences(of: old, with: new)
}
for i in 0..<4 { fused = fused.replacingOccurrences(of: "    const uint \(["K", "N", "tiles_n", "tiles_k"][i]) = \(["shape[0]", "shape[1]", "N / 16u", "K / 16u"][i]);\n", with: "") }
let newDims = """
    const uint q_tiles = shape[1] / 16u;
    const uint k_tiles = shape[3] / 16u;
    const uint v_tiles = shape[5] / 16u;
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
let insertAfter = "uint ntg [[threadgroups_per_grid]]) {"
require(fused.contains(insertAfter), "kernel parameter end not found")
fused = fused.replacingOccurrences(of: insertAfter, with: insertAfter + "\n" + newDims)
let oldLoop = "for (uint tn = tgid; tn < tiles_n; tn += ntg)"
require(fused.contains(oldLoop), "single-projection tile loop changed")
fused = fused.replacingOccurrences(of: oldLoop, with: "for (uint tn = local_tgid; tn < tiles_n; tn += ntg)")
if sabotage == "route" { fused = fused.replacingOccurrences(of: "(projection == 1u ? packed_k : packed_v)", with: "(projection == 1u ? packed_k : packed_k)") }

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let lib = try device.makeLibrary(source: source + "\n" + fused, options: MTLCompileOptions())
func pipeline(_ name: String) throws -> MTLComputePipelineState { try device.makeComputePipelineState(function: lib.makeFunction(name: name)!) }
let base = try pipeline(baseName), fusedPS = try pipeline("research_k4_fused_qkv"), finish = try pipeline("linear_finalize_simd")
func buffer(_ n: Int) -> MTLBuffer { device.makeBuffer(length: n, options: .storageModeShared)! }
func setParams(_ e: MTLComputeCommandEncoder, _ params: [UInt32], _ index: Int) { params.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: index) } }
func gemv(_ e: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, _ w: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ shape: MTLBuffer, _ n: Int) {
    e.setComputePipelineState(ps); e.setBuffer(w, offset: 0, index: 0); e.setBuffer(x, offset: 0, index: 1); e.setBuffer(y, offset: 0, index: 2); e.setBuffer(shape, offset: 0, index: 3)
    e.dispatchThreadgroups(MTLSize(width: n / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
func finalizer(_ e: MTLComputeCommandEncoder, _ raw: MTLBuffer, _ signs: MTLBuffer, _ out: MTLBuffer, _ n: Int) {
    e.setComputePipelineState(finish); e.setBuffer(raw, offset: 0, index: 0); e.setBuffer(signs, offset: 0, index: 1); e.setBuffer(out, offset: 0, index: 2); setParams(e, [UInt32(n / 128)], 3)
    e.dispatchThreadgroups(MTLSize(width: n / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}
func diff32(_ a: MTLBuffer, _ b: MTLBuffer, _ n: Int) -> Int { let x = a.contents().bindMemory(to: UInt32.self, capacity: n), y = b.contents().bindMemory(to: UInt32.self, capacity: n); return (0..<n).reduce(0) { $0 + (x[$1] == y[$1] ? 0 : 1) } }
func diff16(_ a: MTLBuffer, _ b: MTLBuffer, _ n: Int) -> Int { let x = a.contents().bindMemory(to: UInt16.self, capacity: n), y = b.contents().bindMemory(to: UInt16.self, capacity: n); return (0..<n).reduce(0) { $0 + (x[$1] == y[$1] ? 0 : 1) } }

struct Fixture { let label: String; let k: Int; let n: [Int]; let w: [MTLBuffer]; let x: [MTLBuffer]; let shape: MTLBuffer; let serialShapes: [MTLBuffer]; let signs: [MTLBuffer]; let rawA: [MTLBuffer]; let rawB: [MTLBuffer]; let halfA: [MTLBuffer]; let halfB: [MTLBuffer] }
func makeFixture(_ label: String, _ k: Int, _ widths: [Int], _ weights: [MTLBuffer]) -> Fixture {
    require(widths.count == 3 && weights.count == 3, "Q/K/V must have three projections")
    let xs = (0..<3).map { _ in buffer(k * 2) }, signs = widths.map { buffer($0 * 2) }, rawA = widths.map { buffer($0 * 4) }, rawB = widths.map { buffer($0 * 4) }, halfA = widths.map { buffer($0 * 2) }, halfB = widths.map { buffer($0 * 2) }
    for i in 0..<3 { let xp = xs[i].contents().bindMemory(to: UInt16.self, capacity: k); for j in 0..<k { xp[j] = Float16(Float(Int(randomWord() % 2001) - 1000) / 1024).bitPattern }; let sp = signs[i].contents().bindMemory(to: UInt16.self, capacity: widths[i]); for j in 0..<widths[i] { sp[j] = Float16(j % 3 == 0 ? 0.0021 : -0.0017).bitPattern } }
    let shape = buffer(24), dims = shape.contents().bindMemory(to: UInt32.self, capacity: 6), serialShapes = widths.map { _ in buffer(8) }
    for i in 0..<3 { dims[i * 2] = UInt32(k); dims[i * 2 + 1] = UInt32(widths[i]); let local = serialShapes[i].contents().bindMemory(to: UInt32.self, capacity: 2); local[0] = UInt32(k); local[1] = UInt32(widths[i]) }
    return Fixture(label: label, k: k, n: widths, w: weights, x: xs, shape: shape, serialShapes: serialShapes, signs: signs, rawA: rawA, rawB: rawB, halfA: halfA, halfB: halfB)
}
func execute(_ f: Fixture, _ oneDispatch: Bool) -> Double {
    let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    if oneDispatch {
        e.setComputePipelineState(fusedPS)
        for i in 0..<3 { e.setBuffer(f.w[i], offset: 0, index: i); e.setBuffer(f.x[i], offset: 0, index: 3 + i); e.setBuffer(f.rawB[i], offset: 0, index: 6 + i) }
        e.setBuffer(f.shape, offset: 0, index: 9)
        e.dispatchThreadgroups(MTLSize(width: f.n.reduce(0) { $0 + $1 / 16 }, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    } else {
        for i in 0..<3 { gemv(e, base, f.w[i], f.x[i], f.rawA[i], f.serialShapes[i], f.n[i]) }
    }
    if oneDispatch { for i in 0..<3 { finalizer(e, f.rawB[i], f.signs[i], f.halfB[i], f.n[i]) } }
    else { for i in 0..<3 { finalizer(e, f.rawA[i], f.signs[i], f.halfA[i], f.n[i]) } }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted(); require(cb.status == .completed, "QKV command failed: \(String(describing: cb.error))")
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000
}
func compare(_ f: Fixture) {
    _ = execute(f, false); _ = execute(f, true)
    for i in 0..<3 { let raw = diff32(f.rawA[i], f.rawB[i], f.n[i]), half = diff16(f.halfA[i], f.halfB[i], f.n[i]); print("BITS \(f.label) projection=\(i) K=\(f.k) N=\(f.n[i]) raw=\(raw) final_half=\(half)"); require(raw == 0 && half == 0, "fused QKV mismatch \(f.label) projection=\(i) raw=\(raw) half=\(half)") }
    for _ in 0..<16 { _ = execute(f, false); _ = execute(f, true) }
    var a = [Double](), b = [Double](), gains = [Double](), aa = [Double]()
    for _ in 0..<32 { let a0 = execute(f, false), b0 = execute(f, true), b1 = execute(f, true), a1 = execute(f, false); a.append((a0+a1)/2); b.append((b0+b1)/2); gains.append(100*((a0+a1)/(b0+b1)-1)) }
    for _ in 0..<16 { let a0=execute(f,false),a1=execute(f,false),a2=execute(f,false),a3=execute(f,false); aa.append(100*((a0+a3)/(a1+a2)-1)) }
    var fusedAA = [Double]()
    for _ in 0..<16 { let b0=execute(f,true),b1=execute(f,true),b2=execute(f,true),b3=execute(f,true); fusedAA.append(100*((b0+b3)/(b1+b2)-1)) }
    print("TIMING \(f.label) serial_ms=\(median(a)) fused_ms=\(median(b)) gain_pct=\(median(gains)) range=\(gains.min()!)...\(gains.max()!) serial_A_A=\(median(aa)) serial_A_A_range=\(aa.min()!)...\(aa.max()!) fused_A_A=\(median(fusedAA)) fused_A_A_range=\(fusedAA.min()!)...\(fusedAA.max()!)")
    print("PAIRS \(f.label) serial=\(a) fused=\(b) gains=\(gains) serial_A_A=\(aa) fused_A_A=\(fusedAA)")
}

print("ENV device=\(device.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) exact_body=true sabotage=\(sabotage)")
let syntheticK = 128, syntheticWidths = [256, 128, 128]
let syntheticWeights = syntheticWidths.map { n -> MTLBuffer in let w = buffer(syntheticK * n / 2), p = w.contents().bindMemory(to: UInt32.self, capacity: syntheticK*n/8); for i in 0..<(syntheticK*n/8) { p[i] = randomWord() }; return w }
compare(makeFixture("synthetic", syntheticK, syntheticWidths, syntheticWeights))

let model = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_MODEL"] ?? NSHomeDirectory() + "/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
let index = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: model + "/model.safetensors.index.json"))) as! [String: Any], weightMap = index["weight_map"] as! [String: String]
var headers = [String: [String: Any]](), headerSizes = [String: Int]()
func tensor(_ name: String) throws -> MTLBuffer {
    let file = weightMap[name]!, handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: model + "/" + file)); defer { try? handle.close() }
    if headers[file] == nil { let b = try handle.read(upToCount: 8)!, size = b.withUnsafeBytes { Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))) }; headerSizes[file] = size; headers[file] = try JSONSerialization.jsonObject(with: handle.read(upToCount: size)!) as? [String: Any] }
    let meta = headers[file]![name] as! [String: Any], offsets = meta["data_offsets"] as! [NSNumber], bytes = offsets[1].intValue - offsets[0].intValue
    try handle.seek(toOffset: UInt64(8 + headerSizes[file]!) + offsets[0].uint64Value); let data = try handle.read(upToCount: bytes)!; require(data.count == bytes, "truncated tensor \(name)")
    return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared)! }
}
let prefix = "model.language_model.layers.0.self_attn.", names = ["q_proj", "k_proj", "v_proj"], k = 5376
let weights = try names.map { try tensor(prefix + $0 + ".trellis") }, widths = weights.map { $0.length * 2 / k }
compare(makeFixture("real_layer0", k, widths, weights))
print("DONE model_loaded=false product_changed=false")
