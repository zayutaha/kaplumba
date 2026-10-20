import Foundation
import Metal
import Darwin

// Isolated K4 exact-MCG decode screen. Never loads TextModel.
setbuf(stdout, nil)
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let sabotage = ProcessInfo.processInfo.environment["KAPLUMBA_VECTOR_DECODE_SABOTAGE"] ?? ""
let home = ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory() + "/.kaplumba"
let lock = open(home + "/gpu.lock", O_CREAT | O_RDWR, 0o600)
guard lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0 else { exit(75) }
defer { _ = ftruncate(lock, 0); _ = flock(lock, LOCK_UN); close(lock) }
let owner = "4bpw packed MCG screen (pid \(getpid()))\n"
owner.withCString { _ = ftruncate(lock, 0); _ = pwrite(lock, $0, strlen($0), 0) }
func require(_ ok: Bool, _ message: String) { if !ok { FileHandle.standardError.write(Data(("FAIL " + message + "\n").utf8)); exit(1) } }
func read(_ path: String) throws -> String { try String(contentsOfFile: repo + "/" + path, encoding: .utf8) }
func extract(_ src: String, _ name: String) -> String {
    let start = src.range(of: "kernel void " + name + "(")!.lowerBound
    let brace = src[start...].firstIndex(of: "{")!
    var depth = 0, end = brace
    for i in src[brace...].indices { if src[i] == "{" { depth += 1 }; if src[i] == "}" { depth -= 1; if depth == 0 { end = src.index(after: i); break } } }
    return String(src[start..<end])
}
func median(_ values: [Double]) -> Double { let s = values.sorted(); return (s[(s.count - 1) / 2] + s[s.count / 2]) / 2 }
var seed: UInt64 = 0x7391cafef00d1234
func randomWord() -> UInt32 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return UInt32(truncatingIfNeeded: seed) }

let source = try read("crates/kernels/src/linear.metal") + "\n" + read("crates/kernels/src/linear_repacked.metal") + "\n" + read("crates/kernels/src/crux3_decode_algebra.metal")
let baseName = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
let body = extract(source, baseName)
var candidate = body.replacingOccurrences(of: "kernel void " + baseName + "(", with: "kernel void research_k4_packed_mcg(")
let helper = """
static inline mcg_v8 research_extract_k4_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    uint4 c0 = uint4(extract_bits(A_hi, 16u, 16u), extract_bits(A_hi, 12u, 16u), extract_bits(A_hi, 8u, 16u), extract_bits(A_hi, 4u, 16u));
    c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
    const half4 h01 = as_type<half4>(c0.xy), h23 = as_type<half4>(c0.zw);
    const half2 s01 = h01.xz + h01.yw, s23 = h23.xz + h23.yw;
    uint4 c1 = uint4(extract_bits(A_hi, 0u, 16u), ((A_hi << 4) | (A_lo >> 28)) & 0xffffu, ((A_hi << 8) | (A_lo >> 24)) & 0xffffu, ((A_hi << 12) | (A_lo >> 20)) & 0xffffu);
    c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
    const half4 h45 = as_type<half4>(c1.xy), h67 = as_type<half4>(c1.zw);
    const half2 s45 = h45.xz + h45.yw, s67 = h67.xz + h67.yw;
    return mcg_v8 { float4(float2(s01), float2(s23)), float4(float2(s45), float2(s67)) };
}
"""
candidate = candidate.replacingOccurrences(of: "const uint sh0 = lo0 % 32u;", with: "const uint sh0 = lo0 % 32u;\n    const uint rsh0 = 32u - sh0;")
func replaceDecode(_ text: String, _ stateIndex: Int, _ tail: Bool) -> String {
    let window = tail ? "A0" : "A\(stateIndex)"
    let stateMarker = "const uint s = uint(\(window) >> (64u - r));"
    let marker = text.range(of: stateMarker)!
    let start = text.range(of: "#pragma unroll", options: .backwards, range: text.startIndex..<marker.lowerBound)!.lowerBound
    let p = tail ? ["p0", "p1", "p2", "p3"] : ["p\(stateIndex)0", "p\(stateIndex)1", "p\(stateIndex)2", "p\(stateIndex)3"]
    let last = "acc1 += \(p[0]) * v[4] + \(p[1]) * v[5] + \(p[2]) * v[6] + \(p[3]) * v[7];"
    let lastRange = text.range(of: last, range: marker.upperBound..<text.endIndex)!
    let end = text[lastRange.upperBound...].firstIndex(of: "\n").map { text.index(after: $0) } ?? lastRange.upperBound
    let packedName = tail ? "pv" : "pv\(stateIndex)"
    let wa = tail ? "a0" : "w\(stateIndex)a", wb = tail ? "a1" : "w\(stateIndex)b"
    let replacement = """
            const mcg_v8 \(packedName) = research_extract_k4_v_mcg_32(\(wa), \(wb), sh0, rsh0);
            acc0 += \(p[0]) * \(packedName).lo.x + \(p[1]) * \(packedName).lo.y + \(p[2]) * \(packedName).lo.z + \(p[3]) * \(packedName).lo.w;
            acc1 += \(p[0]) * \(packedName).hi.x + \(p[1]) * \(packedName).hi.y + \(p[2]) * \(packedName).hi.z + \(p[3]) * \(packedName).hi.w;
    """ + "\n"
    return text.replacingCharacters(in: start..<end, with: replacement)
}
for i in 0..<4 { candidate = replaceDecode(candidate, i, false) }
candidate = replaceDecode(candidate, 0, true)
if sabotage == "selected-state" { candidate = candidate.replacingOccurrences(of: "pv0.lo.x", with: "(pv0.lo.x + 1.0f)") }
require(!candidate.contains("decode_state(s & 0xffffu, CB)"), "candidate still contains scalar decode loop")

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let lib = try device.makeLibrary(source: source + "\n" + helper + "\n" + candidate, options: MTLCompileOptions())
func pipeline(_ name: String) throws -> MTLComputePipelineState { try device.makeComputePipelineState(function: lib.makeFunction(name: name)!) }
let base = try pipeline(baseName), packed = try pipeline("research_k4_packed_mcg"), finish = try pipeline("linear_finalize_simd")
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
func encode(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ weights: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ shape: MTLBuffer, _ groups: Int, _ weightOffset: Int = 0) {
    e.setComputePipelineState(p); e.setBuffer(weights, offset: weightOffset, index: 0); e.setBuffer(x, offset: 0, index: 1); e.setBuffer(y, offset: 0, index: 2); e.setBuffer(shape, offset: 0, index: 3)
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
func run(_ p: MTLComputePipelineState, _ weights: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ shape: MTLBuffer, _ groups: Int, _ weightOffset: Int = 0) -> Double {
    let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!; encode(e, p, weights, x, y, shape, groups, weightOffset); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    require(cb.status == .completed, "GPU command failed: \(String(describing: cb.error))")
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000
}
func differences(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int, _ width: Int) -> Int {
    if width == 4 { let x = a.contents().bindMemory(to: UInt32.self, capacity: count), y = b.contents().bindMemory(to: UInt32.self, capacity: count); return (0..<count).reduce(0) { $0 + (x[$1] == y[$1] ? 0 : 1) } }
    let x = a.contents().bindMemory(to: UInt16.self, capacity: count), y = b.contents().bindMemory(to: UInt16.self, capacity: count); return (0..<count).reduce(0) { $0 + (x[$1] == y[$1] ? 0 : 1) }
}
func timing(_ label: String, _ a: () -> Double, _ b: () -> Double) {
    for _ in 0..<8 { _ = a(); _ = b() }
    var av = [Double](), bv = [Double](), gain = [Double](), aa = [Double]()
    for _ in 0..<16 { let a0 = a(), b0 = b(), b1 = b(), a1 = a(); av.append((a0 + a1) / 2); bv.append((b0 + b1) / 2); gain.append(100 * ((a0 + a1) / (b0 + b1) - 1)) }
    for _ in 0..<8 { let a0 = a(), a1 = a(), a2 = a(), a3 = a(); aa.append(100 * ((a0 + a3) / (a1 + a2) - 1)) }
    print("TIMING \(label) base_ms=\(median(av)) packed_ms=\(median(bv)) gain_pct=\(median(gain)) gain_range=\(gain.min()!)...\(gain.max()!) A_A_pct=\(median(aa)) A_A_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) base=\(av) packed=\(bv) gains=\(gain) A_A=\(aa)")
}
func compare(_ label: String, _ weights: MTLBuffer, _ k: Int, _ n: Int, _ offset: Int = 0) {
    let x = buffer(k * 2), shape = buffer(8), baseOut = buffer(n * 4), packedOut = buffer(n * 4), signs = buffer(n * 2), baseHalf = buffer(n * 2), packedHalf = buffer(n * 2)
    let xp = x.contents().bindMemory(to: UInt16.self, capacity: k)
    for i in 0..<k { xp[i] = Float16(Float(Int(randomWord() % 2001) - 1000) / 1024).bitPattern }
    let dims = shape.contents().bindMemory(to: UInt32.self, capacity: 2); dims[0] = UInt32(k); dims[1] = UInt32(n)
    let sp = signs.contents().bindMemory(to: UInt16.self, capacity: n); for i in 0..<n { sp[i] = Float16(i % 3 == 0 ? 0.0021 : -0.0017).bitPattern }
    let groups = n / 16
    _ = run(base, weights, x, baseOut, shape, groups, offset); _ = run(packed, weights, x, packedOut, shape, groups, offset)
    let raw = differences(baseOut, packedOut, n, 4)
    let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    for (out, half) in [(baseOut, baseHalf), (packedOut, packedHalf)] { e.setComputePipelineState(finish); e.setBuffer(out, offset: 0, index: 0); e.setBuffer(signs, offset: 0, index: 1); e.setBuffer(half, offset: 0, index: 2); e.setBytes([UInt32(n / 128)], length: 4, index: 3); e.dispatchThreadgroups(MTLSize(width: n / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)) }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted(); require(cb.status == .completed, "finalizer failed")
    let half = differences(baseHalf, packedHalf, n, 2)
    print("BITS \(label) shape=\(k)x\(n) offset=\(offset) raw=\(raw) final_half=\(half)")
    require(raw == 0 && half == 0, "packed MCG differs: \(label), raw=\(raw), half=\(half)")
    timing(label, { run(base, weights, x, baseOut, shape, groups, offset) }, { run(packed, weights, x, packedOut, shape, groups, offset) })
}
print("ENV device=\(device.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) exact_window=true sabotage=\(sabotage)")
for (k, n) in [(128, 128), (592, 256), (5376, 4096), (5376, 21504), (21504, 5376)] {
    let w = buffer(k * n / 2 + 256), words = w.contents().advanced(by: 256).bindMemory(to: UInt32.self, capacity: k * n / 8)
    for i in 0..<(k * n / 8) { words[i] = randomWord() }
    compare("synthetic_\(k)x\(n)", w, k, n, 256)
}

let model = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_MODEL"] ?? NSHomeDirectory() + "/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
let index = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: model + "/model.safetensors.index.json"))) as! [String: Any]
let weightMap = index["weight_map"] as! [String: String]
var headers = [String: [String: Any]](), headerSizes = [String: Int]()
func tensor(_ name: String) throws -> MTLBuffer {
    let file = weightMap[name]!, handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: model + "/" + file)); defer { try? handle.close() }
    if headers[file] == nil { let bytes = try handle.read(upToCount: 8)!; let size = bytes.withUnsafeBytes { Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))) }; headerSizes[file] = size; headers[file] = try JSONSerialization.jsonObject(with: handle.read(upToCount: size)!) as? [String: Any] }
    let meta = headers[file]![name] as! [String: Any], offsets = meta["data_offsets"] as! [NSNumber], length = offsets[1].intValue - offsets[0].intValue
    try handle.seek(toOffset: UInt64(8 + headerSizes[file]!) + offsets[0].uint64Value); let data = try handle.read(upToCount: length)!; require(data.count == length, "truncated tensor \(name)")
    return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: length, options: .storageModeShared)! }
}
for (suffix, k, n) in [("mlp.gate_proj", 5376, 21504), ("mlp.down_proj", 21504, 5376), ("self_attn.k_proj", 5376, 4096)] {
    let name = "model.language_model.layers.0.\(suffix).trellis", weights = try tensor(name)
    compare("real_\(suffix)", weights, k, n)
}
print("DONE model_loaded=false product_changed=false")
