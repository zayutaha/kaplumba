import Foundation
import Metal
import Darwin

setbuf(stdout, nil)

let sabotage = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_SABOTAGE"] ?? ""
let quick = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_QUICK"] == "1"
func require(_ condition: Bool, _ message: String) {
    if !condition { FileHandle.standardError.write(Data(("FAIL " + message + "\n").utf8)); exit(1) }
}

// Isolated research only. Reads shipped Metal sources; never edits product files.
// The process owns the same nonblocking GPU flock as the engine and does not
// spawn an engine child or load the full model.
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let home = ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? (NSHomeDirectory() + "/.kaplumba")
let lock = open(home + "/gpu.lock", O_CREAT | O_RDWR, 0o600)
guard lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0 else { exit(75) }
defer { _ = ftruncate(lock, 0); _ = flock(lock, LOCK_UN); close(lock) }
let owner = "\(getpid())\n"
owner.withCString { p in _ = ftruncate(lock, 0); _ = pwrite(lock, p, strlen(p), 0) }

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
func renamed(_ source: String, _ old: String, _ new: String) -> String {
    source.replacingOccurrences(of: "kernel void " + old + "(", with: "kernel void " + new + "(")
}
func median(_ a: [Double]) -> Double { let s = a.sorted(); return (s[(s.count - 1) / 2] + s[s.count / 2]) / 2 }
var seed: UInt64 = 0x7391cafef00d1234
func randomWord() -> UInt32 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return UInt32(truncatingIfNeeded: seed) }
func state32(_ a: UInt32, _ b: UInt32, _ i: Int) -> UInt32 {
    switch i {
    case 0: return ((a << 4) | (b >> 28)) & 65535
    case 1: return ((a << 8) | (b >> 24)) & 65535
    case 2: return ((a << 12) | (b >> 20)) & 65535
    default: return (b >> UInt32(28 - 4 * i)) & 65535
    }
}
func ringReference(_ w: [UInt32], _ lane: Int, _ i: Int) -> UInt32 {
    let start = (lane * 8 + i) * 4 + 4 + 1024 - 16
    var s: UInt32 = 0
    for bit in 0..<16 {
        let p = (start + bit) % 1024
        s = (s << 1) | ((w[p / 32] >> UInt32(31 - p % 32)) & 1)
    }
    return s
}
var basisCount = 0
var mutationCount = 0
for bit in 0..<1024 {
    var w = [UInt32](repeating: 0, count: 32); w[bit / 32] = 1 << UInt32(bit % 32)
    for lane in 0..<32 { for i in 0..<8 {
        let ref = ringReference(w, lane, i)
        precondition(state32(w[(lane + 31) % 32], w[lane], i) == ref, "CPU ring mismatch bit=\(bit) lane=\(lane) i=\(i)")
        if state32(w[(lane + 30) % 32], w[lane], i) != ref { mutationCount += 1 }
        basisCount += 1
    } }
}
precondition(mutationCount > 0)
print("CPU_RING comparisons=\(basisCount) wrong_neighbor_differences=\(mutationCount)")

let linear = try read("crates/kernels/src/linear.metal")
let repacked = try read("crates/kernels/src/linear_repacked.metal")
let crux = try read("crates/kernels/src/crux3_decode_algebra.metal")
let elements = try read("crates/kernels/src/elements.metal")
let baseName = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
let body = kernel(repacked, baseName)
var native = renamed(body, baseName, "research_k4_native32")
for n in 0..<4 {
    native = native.replacingOccurrences(of: "const ulong w\(n)a = t\(n)[j0], w\(n)b = t\(n)[j1];", with: "const uint w\(n)a = t\(n)[j0], w\(n)b = t\(n)[j1];")
    native = native.replacingOccurrences(of: "const ulong A\(n) = ((w\(n)a << 32) | w\(n)b) << sh0;", with: "const uint2 A\(n) = uint2(w\(n)a, w\(n)b);")
    native = native.replacingOccurrences(of: "const uint s = uint(A\(n) >> (64u - r));", with: "const uint s = research_state32(A\(n).x, A\(n).y, i);")
}
native = native.replacingOccurrences(of: "const ulong a0 = t0[j0], a1 = t0[j1];", with: "const uint a0 = t0[j0], a1 = t0[j1];")
native = native.replacingOccurrences(of: "const ulong A0 = ((a0 << 32) | a1) << sh0;", with: "const uint2 A0 = uint2(a0, a1);")
precondition(!native.contains("ulong") && native.components(separatedBy: "research_state32(").count == 6)
let nativeBad = renamed(native, "research_k4_native32", "research_k4_native32_bad").replacingOccurrences(of: "decode_state(s & 0xffffu, CB)", with: "decode_state((s ^ 1u) & 0xffffu, CB)")
let clone = renamed(body, baseName, "research_k4_clone")
var grid = renamed(body, baseName, "research_k4_grouped")
grid = grid.replacingOccurrences(of: "const device ushort *packed [[buffer(0)]],\n    const device half *x [[buffer(1)]],\n    device float *y [[buffer(2)]],\n    constant const uint *shape [[buffer(3)]],", with: "const device ushort *packed_a [[buffer(0)]],\n    const device ushort *packed_b [[buffer(1)]],\n    const device half *input_x [[buffer(2)]],\n    device float *y_a [[buffer(3)]],\n    device float *y_b [[buffer(4)]],\n    constant const uint *shape [[buffer(5)]],")
grid = grid.replacingOccurrences(of: "for (uint tn = tgid; tn < tiles_n; tn += ntg)", with: "const bool second = tgid >= tiles_n;\n    const device ushort *packed = second ? packed_b : packed_a;\n    const device half *x = input_x + (second ? shape[3] : 0u);\n    device float *y = second ? y_b : y_a;\n    for (uint tn = second ? tgid - tiles_n : tgid; tn < tiles_n; tn += ntg / 2u)")
precondition(grid.contains("packed_a [[buffer(0)]]") && grid.contains("ntg / 2u"))
let gridBad = renamed(grid,"research_k4_grouped","research_k4_grouped_bad").replacingOccurrences(of:"second ? shape[3] : 0u",with:"0u")
let fusedName = "linear_finalize_gated_gelu_and_down_input_transform"
let fusedBody = kernel(linear, fusedName)
var fused = renamed(fusedBody, fusedName, "research_k4_finalize")
let rounding = (0..<4).map { "g\($0) = float(half(g\($0))); u\($0) = float(half(u\($0)));" }.joined(separator: "\n    ")
fused = fused.replacingOccurrences(of: "float v0 =", with: rounding + "\n    float v0 =")
let fusedBad = renamed(fused, "research_k4_finalize", "research_k4_finalize_bad").replacingOccurrences(of: "g0 = float(half(g0));", with: "/* mutation: omit Gate FP16 boundary */")
let helpers = """
static inline uint research_state32(uint a, uint b, uint i) {
    switch(i) {
      case 0u: return ((a << 4u) | (b >> 28u)) & 65535u;
      case 1u: return ((a << 8u) | (b >> 24u)) & 65535u;
      case 2u: return ((a << 12u) | (b >> 20u)) & 65535u;
      default: return (b >> (28u - 4u*i)) & 65535u;
    }
}
kernel void research_mcg(device ushort *y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if(i < 65536u) y[i] = as_type<ushort>(half(decode_state(i, 1u)));
}
kernel void research_mcg_bad(device ushort *y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if(i < 65536u) y[i] = as_type<ushort>(half(decode_state(i ^ 1u, 1u)));
}
kernel void research_ring_gpu(const device uint *w [[buffer(0)]], device uint *ref [[buffer(1)]], device uint *cand [[buffer(2)]], device uint *bad [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    uint tile = gid / 256u, lane = (gid / 8u) % 32u, i = gid % 8u;
    const device uint *t = w + tile * 32u;
    uint a = t[(lane + 31u) % 32u], b = t[lane];
    ulong window = ((ulong(a) << 32u) | ulong(b)) << 20u;
    ref[gid] = uint(window >> (48u - 4u*i)) & 65535u;
    cand[gid] = research_state32(a,b,i);
    bad[gid] = research_state32(t[(lane + 30u)%32u],b,i);
}
"""
let additions = helpers + "\n" + clone + "\n" + native + "\n" + nativeBad + "\n" + fused + "\n" + fusedBad + "\n" + grid + "\n" + gridBad
let shaderOutput = ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_SHADER"]
if let path = shaderOutput { try additions.write(toFile: path, atomically: true, encoding: .utf8) }
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions() // production default; do not change math mode
let productionSource = linear + "\n" + repacked + "\n" + crux
let productionLibrary = try device.makeLibrary(source: productionSource, options: options)
let library = try device.makeLibrary(source: productionSource + "\n" + additions, options: options)
let elementLibrary = try device.makeLibrary(source: elements, options: options)
print("ENV device=\(device.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) math=default sabotage=\(sabotage) quick=\(quick)")
func pipeline(_ name: String, _ lib: MTLLibrary? = nil) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: (lib ?? library).makeFunction(name: name)!)
}
let basePS = try pipeline(baseName,productionLibrary), clonePS = try pipeline("research_k4_clone")
let nativePS = try pipeline("research_k4_native32"), badPS = try pipeline("research_k4_native32_bad")
let finalPS = try pipeline("linear_finalize_simd",productionLibrary), inputPS = try pipeline("linear_input_transform",productionLibrary)
let geluPS = try pipeline("gated_gelu", elementLibrary)
let fusedPS = try pipeline(sabotage == "rounding" ? "research_k4_finalize_bad" : "research_k4_finalize"), fusedBadPS = try pipeline("research_k4_finalize_bad")
let unroundedPS = try pipeline(fusedName,productionLibrary)
let gridPS = try pipeline(sabotage == "grouped" ? "research_k4_grouped_bad" : "research_k4_grouped"), gridBadPS = try pipeline("research_k4_grouped_bad")
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
func encode(_ e: MTLComputeCommandEncoder, _ ps: MTLComputePipelineState, _ buffers: [(MTLBuffer, Int)], _ shape: [UInt32], _ groups: Int, _ threads: Int = 256) {
    e.setComputePipelineState(ps)
    for (i, b) in buffers.enumerated() { e.setBuffer(b.0, offset: b.1, index: i) }
    if !shape.isEmpty { shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: buffers.count) } }
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
}
func execute(_ work: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    work(e); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    precondition(cb.status == .completed, "GPU command failed: \(String(describing: cb.error))")
    let elapsed = (cb.gpuEndTime - cb.gpuStartTime) * 1000
    precondition(elapsed.isFinite && elapsed > 0)
    return elapsed
}
func differences(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int, _ width: Int = 4) -> Int {
    if width == 4 {
        let pa = a.contents().bindMemory(to: UInt32.self, capacity: count), pb = b.contents().bindMemory(to: UInt32.self, capacity: count)
        return (0..<count).reduce(0) { $0 + (pa[$1] == pb[$1] ? 0 : 1) }
    }
    let pa = a.contents().bindMemory(to: UInt16.self, capacity: count), pb = b.contents().bindMemory(to: UInt16.self, capacity: count)
    return (0..<count).reduce(0) { $0 + (pa[$1] == pb[$1] ? 0 : 1) }
}
func paired(_ label: String, _ a: () -> Double, _ b: () -> Double) {
    for _ in 0..<12 { _ = a(); _ = b() }
    var av = [Double](), bv = [Double](), gains = [Double](), aa = [Double]()
    for _ in 0..<16 { let a0 = a(), b0 = b(), b1 = b(), a1 = a(); av.append((a0+a1)/2); bv.append((b0+b1)/2); gains.append(100*((a0+a1)/(b0+b1)-1)) }
    for _ in 0..<8 { let a0=a(), a1=a(), a2=a(), a3=a(); aa.append(100*((a0+a3)/(a1+a2)-1)) }
    print("TIMING \(label) A_ms=\(median(av)) B_ms=\(median(bv)) paired_gain_pct=\(median(gains)) range=\(gains.min()!)...\(gains.max()!) AA_pct=\(median(aa)) AA_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) A=\(av) B=\(bv) gains=\(gains) AA=\(aa)")
}

let mcg = buffer(65536*2), mcgBad = buffer(65536*2)
_ = execute { e in encode(e, try! pipeline(sabotage == "mcg" ? "research_mcg_bad" : "research_mcg"), [(mcg,0)], [], 256) }
_ = execute { e in encode(e, try! pipeline("research_mcg_bad"), [(mcgBad,0)], [], 256) }
let mp = mcg.contents().bindMemory(to: UInt16.self, capacity:65536)
var mcgWrong = 0
for s in 0..<65536 {
    let bits = ((UInt32(s) &* 0xCBAC1FED) & 0x8fff8fff) ^ 0x3b603b60
    let lo = Float16(bitPattern: UInt16(truncatingIfNeeded:bits)), hi = Float16(bitPattern: UInt16(bits>>16))
    let ref = Float16(Float(lo)+Float(hi)).bitPattern
    if mp[s] != ref { mcgWrong += 1 }
}
let mcgMutation = differences(mcg, mcgBad,65536,2)
print("GPU_MCG states=65536 cpu_differences=\(mcgWrong) mutation_differences=\(mcgMutation)")
require(mcgWrong == 0,"MCG CPU/GPU bit equality: \(mcgWrong) differing states")
precondition(mcgMutation > 0)
let ringInput=buffer(1024*128), ringOutputs=(0..<3).map{_ in buffer(262144*4)}
memset(ringInput.contents(),0,ringInput.length)
let rp=ringInput.contents().bindMemory(to:UInt32.self,capacity:1024*32)
for bit in 0..<1024 {rp[bit*32+bit/32]=1<<UInt32(bit%32)}
_=execute{e in encode(e,try! pipeline("research_ring_gpu"),[(ringInput,0)]+ringOutputs.map{($0,0)},[],1024)}
let ringDiff=differences(ringOutputs[0],ringOutputs[sabotage == "ring" ? 2 : 1],262144), ringBad=differences(ringOutputs[0],ringOutputs[2],262144)
print("GPU_RING comparisons=262144 native_differences=\(ringDiff) wrong_neighbor_differences=\(ringBad)")
require(ringDiff==0,"GPU ring bit equality: \(ringDiff) differing states")
precondition(ringBad>0)

var nativeQualified = true
for (K,N) in [(128,128),(256,256),(592,256),(1024,1024),(5376,2048),(5376,4096),(5376,8192),(5376,16384),(8192,5376),(16384,5376),(5376,21504),(21504,5376)] {
    let packed = buffer(K*N/2+256), wp = packed.contents().advanced(by:256).bindMemory(to:UInt32.self,capacity:K*N/8)
    for i in 0..<K*N/8 { wp[i] = randomWord() }
    let x=buffer(K*2), xp=x.contents().bindMemory(to:UInt16.self,capacity:K)
    for i in 0..<K { xp[i] = Float16(Float(Int(randomWord()%2001)-1000)/1024).bitPattern }
    let out=(0..<4).map{_ in buffer(N*4)}, finals=(0..<4).map{_ in buffer(N*2)}, signs=buffer(N*2)
    let sp=signs.contents().bindMemory(to:UInt16.self,capacity:N)
    for i in 0..<N { sp[i]=Float16(i%3 == 0 ? Float(0.0021) : Float(-0.0017)).bitPattern }
    let ps=[basePS,clonePS,nativePS,badPS]
    for a in 0..<4 {
        memset(out[a].contents(),0xff,N*4)
        _ = execute { e in encode(e,ps[a],[(packed,256),(x,0),(out[a],0)],[UInt32(K),UInt32(N)],N/16) }
        _ = execute { e in encode(e,finalPS,[(out[a],0),(signs,0),(finals[a],0)],[UInt32(N/128)],N/128,32) }
    }
    let raw=(1..<4).map{differences(out[0],out[$0],N)}, fin=(1..<4).map{differences(finals[0],finals[$0],N,2)}
    let bp=out[0].contents().bindMemory(to:Float.self,capacity:N)
    precondition((0..<N).allSatisfy{bp[$0].isFinite},"unwritten/nonfinite baseline output")
    print("GEMV K=\(K) N=\(N) packed_offset=256 raw_clone_native_bad=\(raw) fp16_clone_native_bad=\(fin)")
    precondition(raw[0]==0 && fin[0]==0 && raw[2]>0,"clone or mutation sensitivity failed")
    if raw[1] != 0 || fin[1] != 0 { nativeQualified=false }
}
print("NATIVE32_QUALIFIED \(nativeQualified)")

var fusedQualified = true
for (N,fixture) in [128,256,1024,5376,21504].flatMap({n in ["random","half_edges","signed_zero"].map{(n,$0)}}) {
    let g=buffer(N*4),u=buffer(N*4),gs=buffer(N*2),us=buffer(N*2),ds=buffer(N*2)
    let gp=g.contents().bindMemory(to:Float.self,capacity:N),up=u.contents().bindMemory(to:Float.self,capacity:N)
    let gsp=gs.contents().bindMemory(to:UInt16.self,capacity:N),usp=us.contents().bindMemory(to:UInt16.self,capacity:N),dsp=ds.contents().bindMemory(to:UInt16.self,capacity:N)
    for i in 0..<N {
        gp[i]=Float(Int(randomWord()%200001)-100000)/16384
        up[i]=Float(Int(randomWord()%200001)-100000)/32768
        gsp[i]=Float16(Float(Int(randomWord()%1501)+1)/8192).bitPattern
        usp[i]=Float16(-Float(Int(randomWord()%1501)+1)/8192).bitPattern
        dsp[i]=Float16(Float(Int(randomWord()%1501)+1)/2048).bitPattern
        if fixture == "half_edges" {
            let edges:[Float]=[0,-0.0,0x1p-24,-0x1p-24,0x1p-14,-0x1p-14,1+0x1p-11,1-0x1p-12,-1-0x1p-11,8+0x1p-8,-8-0x1p-8]
            gp[i]=edges[i%edges.count];up[i]=edges[(i*5+3)%edges.count]
            gsp[i]=Float16(i%2==0 ? 1.0 : -1.0).bitPattern
            usp[i]=Float16(i%3==0 ? -0.5 : 0.125).bitPattern
            dsp[i]=Float16(i%2==0 ? 0.5 : -0.5).bitPattern
        } else if fixture == "signed_zero" {
            gp[i]=Float(bitPattern:i%2==0 ? 0 : 0x80000000)
            up[i]=Float(bitPattern:i%3==0 ? 0x80000000 : 0)
        }
    }
    let gh=buffer(N*2),uh=buffer(N*2),act=buffer(N*2),ref=buffer(N*2),cand=buffer(N*2),bad=buffer(N*2),unrounded=buffer(N*2)
    func ordinary(_ e:MTLComputeCommandEncoder){encode(e,finalPS,[(g,0),(gs,0),(gh,0)],[UInt32(N/128)],N/128,32);encode(e,finalPS,[(u,0),(us,0),(uh,0)],[UInt32(N/128)],N/128,32);encode(e,geluPS,[(gh,0),(uh,0),(act,0)],[UInt32(N)],(N+255)/256);encode(e,inputPS,[(act,0),(ds,0),(ref,0)],[UInt32(N/128)],N/128,32)}
    func fusedRun(_ e:MTLComputeCommandEncoder,_ ps:MTLComputePipelineState,_ output:MTLBuffer){encode(e,ps,[(g,0),(gs,0),(u,0),(us,0),(ds,0),(output,0)],[UInt32(N/128)],N/128,32)}
    _=execute{ordinary($0)};_=execute{fusedRun($0,fusedPS,cand)};_=execute{fusedRun($0,fusedBadPS,bad)};_=execute{fusedRun($0,unroundedPS,unrounded)}
    let diff=differences(ref,cand,N,2),mutation=differences(cand,bad,N,2),old=differences(ref,unrounded,N,2)
    print("FINALIZER N=\(N) fixture=\(fixture) exact_candidate_differences=\(diff) omitted_half_mutation=\(mutation) existing_K3_differences=\(old)")
    if diff != 0 {
        let a=ref.contents().bindMemory(to:UInt16.self,capacity:N),b=cand.contents().bindMemory(to:UInt16.self,capacity:N)
        for i in (0..<N).filter({a[$0] != b[$0]}).prefix(8) {print("FINALIZER_FIRST_DIFFERENCE N=\(N) fixture=\(fixture) index=\(i) ref=\(String(format:"%04x",a[i])) candidate=\(String(format:"%04x",b[i])) ref_value=\(Float(Float16(bitPattern:a[i]))) candidate_value=\(Float(Float16(bitPattern:b[i])))")}
    }
    if sabotage == "rounding" {require(diff==0,"K4 finalizer bit equality N=\(N) fixture=\(fixture): \(diff) differing outputs")}
    if fixture == "random" {precondition(mutation>0,"round-boundary mutation was not detected")}
    if diff != 0 {fusedQualified=false}
    if N==21504 && fixture == "random" && fusedQualified && !quick { paired("finalizer_cached_N21504",{execute{e in for _ in 0..<512 {ordinary(e)}}/512},{execute{e in for _ in 0..<512 {fusedRun(e,fusedPS,cand)}}/512}) }
}
print("FINALIZER_QUALIFIED \(fusedQualified)")

var gridQualified=true
for (K,N) in [(128,128),(256,256),(592,256),(1024,1024),(5376,21504)] {
    let weights=(0..<2).map{_ in buffer(K*N/2)},x=buffer(K*4)
    for w in weights {let p=w.contents().bindMemory(to:UInt32.self,capacity:K*N/8);for i in 0..<K*N/8 {p[i]=randomWord()}}
    let xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K {xp[i]=Float16(Float(Int(randomWord()%2001)-1000)/1024).bitPattern}
    let out=(0..<3).map{_ in (0..<2).map{_ in buffer(N*4)}}
    _=execute{e in for a in 0..<2 {encode(e,basePS,[(weights[a],0),(x,a*K*2),(out[0][a],0)],[UInt32(K),UInt32(N)],N/16)}}
    for (arm,ps) in [(1,gridPS),(2,gridBadPS)] {_=execute{e in encode(e,ps,[(weights[0],0),(weights[1],0),(x,0),(out[arm][0],0),(out[arm][1],0)],[UInt32(K),UInt32(N),UInt32(N),UInt32(K)],N/8)}}
    let diffs=(0..<2).map{differences(out[0][$0],out[1][$0],N)}, bad=differences(out[1][1],out[2][1],N)
    print("GROUPED K=\(K) N=\(N) raw_differences=\(diffs) wrong_up_input_differences=\(bad)")
    if sabotage == "grouped" {require(diffs.allSatisfy{$0==0},"K4 grouped raw bit equality K=\(K) N=\(N): \(diffs) differing outputs")}
    precondition(bad>0,"wrong-input mutation not detected")
    if diffs.contains(where:{$0 != 0}) {gridQualified=false}
}
print("GROUPED_QUALIFIED \(gridQualified)")
func realTensor(_ name:String) throws -> MTLBuffer {
    let dir=ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_MODEL"] ?? (NSHomeDirectory()+"/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020")
    let index=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:dir+"/model.safetensors.index.json"))) as! [String:Any]
    let map=index["weight_map"] as! [String:String]
    let fh=try FileHandle(forReadingFrom:URL(fileURLWithPath:dir+"/"+map[name]!));defer{try? fh.close()}
    let headSizeData=try fh.read(upToCount:8)!
    let headSize=headSizeData.withUnsafeBytes{Int(UInt64(littleEndian:$0.loadUnaligned(as:UInt64.self)))}
    let header=try JSONSerialization.jsonObject(with:try fh.read(upToCount:headSize)!) as! [String:Any]
    let meta=header[name] as! [String:Any],offsets=meta["data_offsets"] as! [NSNumber]
    let length=offsets[1].intValue-offsets[0].intValue
    try fh.seek(toOffset:UInt64(8+headSize)+offsets[0].uint64Value)
    let data=try fh.read(upToCount:length)!
    require(data.count==length,"truncated real tensor \(name)")
    print("REAL_TENSOR \(name) bytes=\(length)")
    return data.withUnsafeBytes{device.makeBuffer(bytes:$0.baseAddress!,length:length,options:.storageModeShared)!}
}
do {
    let K=5376,N=21504,prefix="model.language_model.layers.0.mlp."
    let weights=[try realTensor(prefix+"gate_proj.trellis"),try realTensor(prefix+"up_proj.trellis")]
    let inputSigns=[try realTensor(prefix+"gate_proj.suh"),try realTensor(prefix+"up_proj.suh")]
    let outputSigns=[try realTensor(prefix+"gate_proj.svh"),try realTensor(prefix+"up_proj.svh")]
    let downSigns=try realTensor(prefix+"down_proj.suh")
    let x=buffer(K*4),input=buffer(K*2)
    let ip=input.contents().bindMemory(to:UInt16.self,capacity:K)
    for i in 0..<K {ip[i]=Float16(sin(Float(i)*0.017)).bitPattern}
    _=execute{e in for a in 0..<2{encode(e,inputPS,[(input,0),(inputSigns[a],0),(x,a*K*2)],[UInt32(K/128)],K/128,32)}}
    let out=(0..<2).map{_ in [buffer(N*4),buffer(N*4)]}
    _=execute{e in for a in 0..<2{encode(e,basePS,[(weights[a],0),(x,a*K*2),(out[0][a],0)],[UInt32(K),UInt32(N)],N/16)}}
    _=execute{e in encode(e,gridPS,[(weights[0],0),(weights[1],0),(x,0),(out[1][0],0),(out[1][1],0)],[UInt32(K),UInt32(N),UInt32(N),UInt32(K)],N/8)}
    let rawDiff=(0..<2).map{differences(out[0][$0],out[1][$0],N)}
    if rawDiff.contains(where:{$0 != 0}){gridQualified=false}
    let gh=buffer(N*2),uh=buffer(N*2),act=buffer(N*2),ref=buffer(N*2),cand=buffer(N*2)
    _=execute{e in encode(e,finalPS,[(out[0][0],0),(outputSigns[0],0),(gh,0)],[UInt32(N/128)],N/128,32);encode(e,finalPS,[(out[0][1],0),(outputSigns[1],0),(uh,0)],[UInt32(N/128)],N/128,32);encode(e,geluPS,[(gh,0),(uh,0),(act,0)],[UInt32(N)],N/256);encode(e,inputPS,[(act,0),(downSigns,0),(ref,0)],[UInt32(N/128)],N/128,32)}
    _=execute{e in encode(e,fusedPS,[(out[1][0],0),(outputSigns[0],0),(out[1][1],0),(outputSigns[1],0),(downSigns,0),(cand,0)],[UInt32(N/128)],N/128,32)}
    let finalDiff=differences(ref,cand,N,2)
    print("REAL_WEIGHTS_SYNTHETIC_ACTIVATION raw_grouped_differences=\(rawDiff) combined_finalizer_differences=\(finalDiff)")
    require(finalDiff==0,"real-weight combined finalizer bit equality: \(finalDiff) differing outputs")
}
if gridQualified && !quick {
    let K=5376,N=21504,slots=4,bytes=5376*21504/2
    let weights=(0..<slots*2).map{_ in buffer(bytes)},x=buffer(K*4),out=[buffer(N*4),buffer(N*4)]
    for w in weights {let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=randomWord()}}
    let xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(randomWord()%2001)-1000)/1024).bitPattern}
    func separate()->Double {execute{e in for s in 0..<slots {for a in 0..<2 {encode(e,basePS,[(weights[2*s+a],0),(x,a*K*2),(out[a],0)],[UInt32(K),UInt32(N)],N/16)}}}/Double(slots)}
    func grouped()->Double {execute{e in for s in 0..<slots {encode(e,gridPS,[(weights[2*s],0),(weights[2*s+1],0),(x,0),(out[0],0),(out[1],0)],[UInt32(K),UInt32(N),UInt32(N),UInt32(K)],N/8)}}/Double(slots)}
    print("GROUPED_ROTATING bytes=\(bytes*slots*2)")
    paired("grouped_gate_up",separate,grouped)
} else if !gridQualified {print("REJECT grouped: compiled raw equality failed; no performance timing")}
else {print("SKIP grouped timing: quick validation mode")}

if nativeQualified {
    for (K,N) in [(5376,5376),(5376,21504),(21504,5376)] {
        let bytes=K*N/2, slots=max(8,(384*1024*1024+bytes-1)/bytes)
        let weights=(0..<slots).map{_ in buffer(bytes)},x=buffer(K*2),out=buffer(N*4)
        for w in weights {let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=randomWord()}}
        let xp=x.contents().bindMemory(to:UInt16.self,capacity:K);for i in 0..<K {xp[i]=Float16(Float(Int(randomWord()%2001)-1000)/1024).bitPattern}
        func timed(_ ps:MTLComputePipelineState)->Double {execute {e in for w in weights {encode(e,ps,[(w,0),(x,0),(out,0)],[UInt32(K),UInt32(N)],N/16)}}/Double(slots)}
        print("ROTATING K=\(K) N=\(N) slots=\(slots) bytes=\(bytes*slots)")
        paired("native32_K\(K)_N\(N)",{timed(basePS)},{timed(nativePS)})
        let checksum=out.contents().bindMemory(to:UInt32.self,capacity:N);print("CHECKSUM \(checksum[0]) \(checksum[N-1])")
    }
} else { print("REJECT native32: compiled bit equality failed; no performance timing") }
print("DONE product_sources_unchanged=true full_model_loaded=false")
