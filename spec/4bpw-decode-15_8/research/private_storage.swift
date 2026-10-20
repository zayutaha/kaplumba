import Foundation
import Metal
import Darwin

// Isolated placement screen. Loads three tensors only; never loads TextModel.
setbuf(stdout, nil)
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let home = ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory() + "/.kaplumba"
let lock = open(home + "/gpu.lock", O_CREAT | O_RDWR, 0o600)
guard lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0 else { exit(75) }
defer { _ = ftruncate(lock, 0); _ = flock(lock, LOCK_UN); close(lock) }
let owner = "4bpw private storage screen (pid \(getpid()))\n"
owner.withCString { _ = ftruncate(lock, 0); _ = pwrite(lock, $0, strlen($0), 0) }
func require(_ value: Bool, _ message: String) { if !value { FileHandle.standardError.write(Data(("FAIL " + message + "\n").utf8)); exit(1) } }
func read(_ path: String) throws -> String { try String(contentsOfFile: repo + "/" + path, encoding: .utf8) }
func kernel(_ source: String, _ name: String) -> String {
    let start = source.range(of: "kernel void " + name + "(")!.lowerBound
    let brace = source[start...].firstIndex(of: "{")!
    var depth = 0
    var end = brace
    for i in source[brace...].indices {
        if source[i] == "{" { depth += 1 }
        if source[i] == "}" { depth -= 1; if depth == 0 { end = source.index(after: i); break } }
    }
    return String(source[start..<end])
}
func median(_ values: [Double]) -> Double { let s = values.sorted(); return (s[(s.count - 1) / 2] + s[s.count / 2]) / 2 }
var seed: UInt64 = 0x7391cafef00d1234
func randomWord() -> UInt32 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return UInt32(truncatingIfNeeded: seed) }

let model = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_MODEL"] ?? NSHomeDirectory() + "/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
let index = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: model + "/model.safetensors.index.json"))) as! [String: Any]
let weightMap = index["weight_map"] as! [String: String]
var headers = [String: [String: Any]](), headerSizes = [String: Int]()
func tensor(_ name: String) throws -> MTLBuffer {
    let file = weightMap[name]!, handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: model + "/" + file)); defer { try? handle.close() }
    if headers[file] == nil {
        let bytes = try handle.read(upToCount: 8)!
        let size = bytes.withUnsafeBytes { Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))) }
        headerSizes[file] = size
        headers[file] = try JSONSerialization.jsonObject(with: handle.read(upToCount: size)!) as? [String: Any]
    }
    let metadata = headers[file]![name] as! [String: Any], offsets = metadata["data_offsets"] as! [NSNumber]
    let length = offsets[1].intValue - offsets[0].intValue
    try handle.seek(toOffset: UInt64(8 + headerSizes[file]!) + offsets[0].uint64Value)
    let data = try handle.read(upToCount: length)!
    require(data.count == length, "truncated tensor \(name)")
    return data.withUnsafeBytes { MTLCreateSystemDefaultDevice()!.makeBuffer(bytes: $0.baseAddress!, length: length, options: .storageModeShared)! }
}

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let source = try read("crates/kernels/src/linear.metal") + "\n" + read("crates/kernels/src/linear_repacked.metal") + "\n" + read("crates/kernels/src/crux3_decode_algebra.metal")
let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
let name = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
func buffer(_ bytes: Int, _ mode: MTLStorageMode = .shared) -> MTLBuffer! {
    device.makeBuffer(length: bytes, options: mode == .private ? .storageModePrivate : .storageModeShared)
}
func copyPrivate(_ shared: MTLBuffer) -> (MTLBuffer, Double) {
    let privateBuffer = buffer(shared.length, .private)!
    let command = queue.makeCommandBuffer()!, blit = command.makeBlitCommandEncoder()!
    blit.copy(from: shared, sourceOffset: 0, to: privateBuffer, destinationOffset: 0, size: shared.length)
    blit.endEncoding(); command.commit(); command.waitUntilCompleted()
    require(command.status == .completed, "private copy failed: \(String(describing: command.error))")
    require(privateBuffer.storageMode == .private, "private allocation is not private")
    return (privateBuffer, (command.gpuEndTime - command.gpuStartTime) * 1000)
}
func encode(_ command: MTLCommandBuffer, _ weights: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ shape: MTLBuffer, _ groups: Int) {
    let e = command.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipeline)
    e.setBuffer(weights, offset: 0, index: 0); e.setBuffer(x, offset: 0, index: 1)
    e.setBuffer(y, offset: 0, index: 2); e.setBuffer(shape, offset: 0, index: 3)
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding()
}
func run(_ weights: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ shape: MTLBuffer, _ groups: Int) -> Double {
    let command = queue.makeCommandBuffer()!; encode(command, weights, x, y, shape, groups); command.commit(); command.waitUntilCompleted()
    require(command.status == .completed, "projection failed: \(String(describing: command.error))")
    return (command.gpuEndTime - command.gpuStartTime) * 1000
}
func pair(_ label: String, _ shared: () -> Double, _ privateRun: () -> Double) {
    for _ in 0..<8 { _ = shared(); _ = privateRun() }
    var aa = [Double](), a = [Double](), b = [Double](), gains = [Double]()
    for _ in 0..<16 {
        let a0 = shared(), b0 = privateRun(), b1 = privateRun(), a1 = shared()
        a.append((a0 + a1) / 2); b.append((b0 + b1) / 2); gains.append(100 * ((a0 + a1) / (b0 + b1) - 1))
    }
    for _ in 0..<8 { let a0 = shared(), a1 = shared(), a2 = shared(), a3 = shared(); aa.append(100 * ((a0 + a3) / (a1 + a2) - 1)) }
    print("TIMING \(label) shared_ms=\(median(a)) private_ms=\(median(b)) gain_pct=\(median(gains)) gain_range=\(gains.min()!)...\(gains.max()!) A_A_pct=\(median(aa)) A_A_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) shared=\(a) private=\(b) gains=\(gains) A_A=\(aa)")
}
func differs(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int) -> Int {
    let x = a.contents().bindMemory(to: UInt32.self, capacity: count), y = b.contents().bindMemory(to: UInt32.self, capacity: count)
    return (0..<count).reduce(0) { $0 + (x[$1] == y[$1] ? 0 : 1) }
}

print("ENV device=\(device.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) storage_modes=shared/private")
for (suffix, k, n) in [("mlp.gate_proj", 5376, 21504), ("mlp.down_proj", 21504, 5376), ("self_attn.k_proj", 5376, 4096)] {
    let tensorName = "model.language_model.layers.0.\(suffix).trellis"
    let sharedWeights = try tensor(tensorName), (privateWeights, copyMs) = copyPrivate(sharedWeights)
    let input = buffer(k * 2)!, sharedOutput = buffer(n * 4)!, privateOutput = buffer(n * 4)!
    let x = input.contents().bindMemory(to: UInt16.self, capacity: k)
    for i in 0..<k { x[i] = Float16(Float(Int(randomWord() % 2001) - 1000) / 1024).bitPattern }
    let shape = buffer(8)!, dims = shape.contents().bindMemory(to: UInt32.self, capacity: 2); dims[0] = UInt32(k); dims[1] = UInt32(n)
    let groups = n / 16
    _ = run(sharedWeights, input, sharedOutput, shape, groups); _ = run(privateWeights, input, privateOutput, shape, groups)
    let differences = differs(sharedOutput, privateOutput, n)
    print("BITS projection=\(suffix) shape=\(k)x\(n) bytes=\(sharedWeights.length) shared_mode=\(sharedWeights.storageMode.rawValue) private_mode=\(privateWeights.storageMode.rawValue) differences=\(differences) blit_ms=\(copyMs)")
    require(differences == 0, "private-storage output mismatch for \(suffix)")
    pair(suffix, { run(sharedWeights, input, sharedOutput, shape, groups) }, { run(privateWeights, input, privateOutput, shape, groups) })
}
print("DONE full_model_loaded=false product_changed=false")
