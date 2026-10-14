# Temporary shipping-source probes

Run Swift probes serially through `scripts/gpuq try --`. Sources are read from the actual repository and compiled with fast math, as the current engine does. No project shader was changed by these probes.

## linear

```swift
import Foundation
import Metal
let source=try String(contentsOfFile:"/Users/zayaantaha/coding/kaplumba/crates/kernels/src/linear.metal",encoding:.utf8)
let device=MTLCreateSystemDefaultDevice()!, queue=device.makeCommandQueue()!
let options=MTLCompileOptions(); options.fastMathEnabled=true
let library=try device.makeLibrary(source:source,options:options)
let names=["linear_gemm_mma","linear_gemm_mma_regpipe","linear_gemm_mma_4sg","linear_gemm_mma_regpipe_k32"]
let pipelines=try names.map{try device.makeComputePipelineState(function:library.makeFunction(name:$0)!)}
let badSource=source.replacingOccurrences(of:"const uint knext = min(kbase + KCHUNK, params.in_features - KCHUNK);",with:"const uint knext = min(kbase + 2u*KCHUNK, params.in_features - KCHUNK);")
precondition(badSource != source)
let badLib=try device.makeLibrary(source:badSource,options:options)
let bad=try device.makeComputePipelineState(function:badLib.makeFunction(name:names[1])!)
func med(_ x:[Double])->Double{let s=x.sorted();return (s[(s.count-1)/2]+s[s.count/2])/2}
func different(_ a:Data,_ b:Data)->Int{a.withUnsafeBytes{ar in b.withUnsafeBytes{br in let p=ar.bindMemory(to:UInt32.self),q=br.bindMemory(to:UInt32.self);var n=0;for i in p.indices{if p[i] != q[i]{n+=1}};return n}}}
var rng:UInt32=3724
func fixture(_ k:Int,_ n:Int,_ m:Int,_ timing:Bool)throws{
 let packed=device.makeBuffer(length:k*n*3/8,options:.storageModeShared)!,input=device.makeBuffer(length:m*k*2,options:.storageModeShared)!,out=device.makeBuffer(length:m*n*4,options:.storageModeShared)!
 let w=packed.contents().bindMemory(to:UInt32.self,capacity:packed.length/4)
 for i in 0..<packed.length/4{rng=rng &* 1664525 &+ 1013904223;w[i]=rng}
 let x=input.contents().bindMemory(to:UInt16.self,capacity:m*k)
 for i in 0..<m*k{rng=rng &* 1664525 &+ 1013904223;x[i]=Float16(Float(Int32(bitPattern:rng))/Float(Int32.max)).bitPattern}
 var params:[UInt32]=[UInt32(k),UInt32(n),UInt32(n/16),48,3,1,UInt32(m),1]
 func run(_ p:MTLComputePipelineState,_ arm:Int,_ copy:Bool)->(Data,Double){
  memset(out.contents(),0x55,out.length)
  let cb=queue.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(p)
  for(i,b)in[packed,input,out].enumerated(){e.setBuffer(b,offset:0,index:i)}
  params.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:3)}
  e.dispatchThreadgroups(MTLSize(width:n/(arm==2 ? 32:64),height:(m+127)/128,depth:1),threadsPerThreadgroup:MTLSize(width:arm==2 ? 128:256,height:1,depth:1));e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed,"\(String(describing:cb.error))")
  return(copy ? Data(bytes:out.contents(),count:out.length):Data(),(cb.gpuEndTime-cb.gpuStartTime)*1000)
 }
 let ref=run(pipelines[0],0,true).0
 for arm in 1...3{let diff=different(ref,run(pipelines[arm],arm,true).0);print("EXACT K=\(k) N=\(n) M=\(m) perm=1 arm=\(names[arm]) raw_fp32_differences=\(diff)");precondition(diff==0)}
 if k>=128{let diff=different(ref,run(bad,1,true).0);print("MUTATION skip next K tile differences=\(diff)");precondition(diff>0)}
 if timing{
  for arm in 0...3{_=run(pipelines[arm],arm,false)}
  for arm in 1...3{
   var a:[Double]=[],b:[Double]=[],g:[Double]=[]
   for _ in 0..<16{let a0=run(pipelines[0],0,false).1,b0=run(pipelines[arm],arm,false).1,b1=run(pipelines[arm],arm,false).1,a1=run(pipelines[0],0,false).1;a += [a0,a1];b += [b0,b1];g.append(100*(1-(b0+b1)/(a0+a1)))}
   print("TIMING K=\(k) N=\(n) M=\(m) arm=\(names[arm]) A=\(med(a)) range=\(a.min()!)-\(a.max()!) B=\(med(b)) range=\(b.min()!)-\(b.max()!) gain_pct=\(med(g)) range=\(g.min()!)-\(g.max()!) wins=\(g.filter{$0>0}.count)/16")
  }
  var aa:[Double]=[];for _ in 0..<16{let a=run(pipelines[0],0,false).1,b=run(pipelines[0],0,false).1;aa.append(100*(1-b/a))};print("AA K=\(k) N=\(n) M=\(m) median_pct=\(med(aa)) range=\(aa.min()!)-\(aa.max()!)")
 }
}
for m in [33,41,127,128,129,757,1024]{try fixture(256,256,m,false)}
try fixture(5376,21504,1024,true)
try fixture(21504,5376,1024,true)
try fixture(5376,16384,1024,true)

```

## attention

```swift
import Foundation
import Metal
setvbuf(stdout, nil, _IOLBF, 0)

let root = "/Users/zayaantaha/coding/kaplumba"
let source = try String(contentsOfFile: root + "/crates/kernels/src/attention.metal", encoding: .utf8)
let a = source.range(of: "static void attention_prefill_flash_body(")!.lowerBound
let z = source.range(of: "#define KAPLUMBA_FA_FLASH(")!.lowerBound
let prefix = String(source[..<a]), body = String(source[a..<z]), suffix = String(source[z...])
func replace(_ text: String, _ old: String, _ new: String) -> String {
    precondition(text.components(separatedBy: old).count == 2, "anchor count: \(old.prefix(50))")
    return text.replacingOccurrences(of: old, with: new)
}
let tileAnchor = "    for (uint base = range_begin; base < range_end; base += TILE) {"
let skip = """
        bool any_live = false;
        const uint pidx0 = base + 2u * lane;
        const uint pidx1 = pidx0 + 1u;
        const uint pk0 = pidx0 < range_end ? key_positions[pidx0] : 0u;
        const uint pk1 = pidx1 < range_end ? key_positions[pidx1] : 0u;
        #pragma unroll
        for (uint pb = 0u; pb < uint(BQ); ++pb) {
            if (q0 + pb >= params.queries) continue;
            const uint pq = query_positions[q0 + pb];
            any_live |= pidx0 < range_end && pk0 <= pq
                && (params.window == 0u || pq - pk0 < params.window);
            any_live |= pidx1 < range_end && pk1 <= pq
                && (params.window == 0u || pq - pk1 < params.window);
        }
        if (!simd_any(any_live)) continue;
"""
let oldStage = """
        threadgroup half *qdst = qstage + (b * uint(NSG) + sg) * uint(HEAD_DIM);
        for (uint c = lane * 8u; c < uint(HEAD_DIM); c += 256u) {
            *reinterpret_cast<threadgroup uint4 *>(qdst + c) =
                *reinterpret_cast<const device uint4 *>(qsrc + c);
        }
"""
let newStage = """
        for (uint c = lane; c < uint(HEAD_DIM); c += 32u) {
            qstage[(b * uint(HEAD_DIM) + c) * uint(NSG) + sg] = qsrc[c];
        }
"""
func variant(_ pruning: Bool, _ transpose: Bool, _ broken: Bool = false) -> String {
    var b = body
    if pruning { b = replace(b, tileAnchor, tileAnchor + "\n" + skip) }
    if transpose {
        b = replace(b, oldStage, newStage)
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + d8 * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8 + 8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + (d8 + 8) * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
    }
    if broken { b = replace(b, "if (!simd_any(any_live)) continue;", "if (base == range_begin || !simd_any(any_live)) continue;") }
    return prefix + b + suffix
}
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let options = MTLCompileOptions(); options.fastMathEnabled = true
let names = ["baseline", "prune", "transpose", "both", "broken"]
let sources = [source, variant(true,false), variant(false,true), variant(true,true), variant(true,false,true)]
let libraries = try sources.map { try device.makeLibrary(source: $0, options: options) }
var pipelines: [[MTLComputePipelineState]] = []
for library in libraries {
    pipelines.append(try ["online_attention_flash_pass_bq1_512_8", "online_attention_flash_pass_512_8"].map {
        try device.makeComputePipelineState(function: library.makeFunction(name: $0)!)
    })
}
var rng: UInt32 = 0x3724c01
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: max(bytes,4), options: .storageModeShared)! }
func fill(_ b: MTLBuffer, _ count: Int, _ scale: Float) {
    let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count {
        rng = rng &* 1664525 &+ 1013904223
        let f = (Float(Int32(bitPattern:rng)) / Float(Int32.max)) * scale
        p[i] = Float16(f).bitPattern
    }
}
func bytes(_ b: MTLBuffer) -> Data { Data(bytes:b.contents(),count:b.length) }
func differs(_ a: Data, _ b: Data, width: Int) -> Int {
    precondition(a.count == b.count)
    return a.withUnsafeBytes { ar in b.withUnsafeBytes { br in
        var n=0
        if width == 4 { let x=ar.bindMemory(to:UInt32.self), y=br.bindMemory(to:UInt32.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        else { let x=ar.bindMemory(to:UInt16.self), y=br.bindMemory(to:UInt16.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        return n
    } }
}
func median(_ x: [Double]) -> Double { let s=x.sorted(); return (s[(s.count-1)/2]+s[s.count/2])/2 }
var failures = 0, cases = 0
func fixture(_ k: Int, _ q: Int, _ bq: Int, _ window: UInt32, _ rotation: Int, _ mode: String, _ timing: Bool) throws {
    let qh=32, kh=4, d=512
    let query=buffer(q*qh*d*2), key=buffer(k*kh*d*2), value=buffer(k*kh*d*2)
    let qp=buffer(q*4), kp=buffer(k*4), out=buffer(q*qh*d*2), state=buffer(q*qh*(d+2)*4)
    fill(query,q*qh*d,1.8); fill(key,k*kh*d,0.107); fill(value,k*kh*d,1.8)
    let pos=kp.contents().bindMemory(to:UInt32.self,capacity:k)
    for i in 0..<k { pos[i]=UInt32((i+rotation)%k) }
    let qpos=qp.contents().bindMemory(to:UInt32.self,capacity:q)
    for i in 0..<q {
        qpos[i]=mode == "dead" ? UInt32(k+4096+i) : UInt32(max(0,k-q)+i)
    }
    var params:[UInt32]=[UInt32(q),UInt32(qh),UInt32(kh),UInt32(d),UInt32(k),Float(1).bitPattern,window,0,0,0,0]
    func run(_ arm: Int, _ raw: Bool, _ capture: Bool = true) -> (Data,Double) {
        memset(out.contents(),0x55,out.length); memset(state.contents(),0x55,state.length)
        params[4]=UInt32(raw ? k+64:k); params[10]=UInt32(raw ? k:0)
        let cb=queue.makeCommandBuffer()!, ce=cb.makeComputeCommandEncoder()!
        ce.setComputePipelineState(pipelines[arm][bq-1])
        for (i,b) in [query,key,value,qp,kp,out,state].enumerated() { ce.setBuffer(b,offset:0,index:i) }
        params.withUnsafeBytes { ce.setBytes($0.baseAddress!,length:$0.count,index:7) }
        ce.dispatchThreadgroups(MTLSize(width:((q+bq-1)/bq)*kh,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
        ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed, "GPU error \(String(describing:cb.error))")
        return (capture ? bytes(raw ? state:out):Data(),(cb.gpuEndTime-cb.gpuStartTime)*1000)
    }
    for raw in [false,true] {
        let baseline=run(0,raw).0
        for arm in 1...3 {
            let actual=run(arm,raw).0, count=differs(baseline,actual,width:raw ? 4:2)
            print("EXACT k=\(k) q=\(q) bq=\(bq) w=\(window) rot=\(rotation) mode=\(mode) raw=\(raw) arm=\(names[arm]) differences=\(count)")
            failures += count; cases += 1
        }
        if mode != "dead" && rotation == 0 && k == 65 {
            let count=differs(baseline,run(4,raw).0,width:raw ? 4:2)
            precondition(count>0,"mutation was not detected")
            print("MUTATION skipped live first tile raw=\(raw) differences=\(count)")
        }
    }
    if timing {
        for arm in 0...3 { _=run(arm,false,false) }
        for arm in 1...3 {
            var a:[Double]=[], b:[Double]=[], gains:[Double]=[]
            for _ in 0..<10 {
                let a0=run(0,false,false).1, b0=run(arm,false,false).1, b1=run(arm,false,false).1, a1=run(0,false,false).1
                a += [a0,a1]; b += [b0,b1]; gains.append(100*(1-(b0+b1)/(a0+a1)))
            }
            print("TIMING k=\(k) q=\(q) bq=\(bq) arm=\(names[arm]) A_ms=\(median(a)) A_range=\(a.min()!)-\(a.max()!) B_ms=\(median(b)) B_range=\(b.min()!)-\(b.max()!) median_gain_pct=\(median(gains)) gain_range=\(gains.min()!)-\(gains.max()!) wins=\(gains.filter{$0>0}.count)/10")
        }
        var aa:[Double]=[]
        for _ in 0..<10 { let x=run(0,false,false).1, y=run(0,false,false).1; aa.append(100*(1-y/x)) }
        print("AA k=\(k) q=\(q) median_pct=\(median(aa)) range=\(aa.min()!)-\(aa.max()!)")
    }
}
for bq in [1,2] {
    for k in [1,7,8,31,63,64,65,127,129,257] { try fixture(k,3,bq,0,0,"normal",false) }
    try fixture(257,5,bq,65,93,"normal",false)
    try fixture(257,5,bq,64,0,"dead",false)
}
precondition(failures == 0,"exactness failed: \(failures) elements")
print("CORRECTNESS comparisons=\(cases) zero differences; mutation detected")
for (k,bq) in [(1024,1),(12288,1),(16384,2),(20480,2)] { try fixture(k,1024,bq,0,0,"normal",true) }
precondition(failures == 0,"large-shape exactness failed: \(failures)")

```

## attention_edge

```swift
import Foundation
import Metal
setvbuf(stdout, nil, _IOLBF, 0)

let root = "/Users/zayaantaha/coding/kaplumba"
let source = try String(contentsOfFile: root + "/crates/kernels/src/attention.metal", encoding: .utf8)
let a = source.range(of: "static void attention_prefill_flash_body(")!.lowerBound
let z = source.range(of: "#define KAPLUMBA_FA_FLASH(")!.lowerBound
let prefix = String(source[..<a]), body = String(source[a..<z]), suffix = String(source[z...])
func replace(_ text: String, _ old: String, _ new: String) -> String {
    precondition(text.components(separatedBy: old).count == 2, "anchor count: \(old.prefix(50))")
    return text.replacingOccurrences(of: old, with: new)
}
let tileAnchor = "    for (uint base = range_begin; base < range_end; base += TILE) {"
let skip = """
        bool any_live = false;
        const uint pidx0 = base + 2u * lane;
        const uint pidx1 = pidx0 + 1u;
        const uint pk0 = pidx0 < range_end ? key_positions[pidx0] : 0u;
        const uint pk1 = pidx1 < range_end ? key_positions[pidx1] : 0u;
        #pragma unroll
        for (uint pb = 0u; pb < uint(BQ); ++pb) {
            if (q0 + pb >= params.queries) continue;
            const uint pq = query_positions[q0 + pb];
            any_live |= pidx0 < range_end && pk0 <= pq
                && (params.window == 0u || pq - pk0 < params.window);
            any_live |= pidx1 < range_end && pk1 <= pq
                && (params.window == 0u || pq - pk1 < params.window);
        }
        if (!simd_any(any_live)) continue;
"""
let oldStage = """
        threadgroup half *qdst = qstage + (b * uint(NSG) + sg) * uint(HEAD_DIM);
        for (uint c = lane * 8u; c < uint(HEAD_DIM); c += 256u) {
            *reinterpret_cast<threadgroup uint4 *>(qdst + c) =
                *reinterpret_cast<const device uint4 *>(qsrc + c);
        }
"""
let newStage = """
        for (uint c = lane; c < uint(HEAD_DIM); c += 32u) {
            qstage[(b * uint(HEAD_DIM) + c) * uint(NSG) + sg] = qsrc[c];
        }
"""
func variant(_ pruning: Bool, _ transpose: Bool, _ broken: Bool = false) -> String {
    var b = body
    if pruning { b = replace(b, tileAnchor, tileAnchor + "\n" + skip) }
    if transpose {
        b = replace(b, oldStage, newStage)
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + d8 * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8 + 8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + (d8 + 8) * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
    }
    if broken { b = replace(b, "if (!simd_any(any_live)) continue;", "if (base == range_begin || !simd_any(any_live)) continue;") }
    return prefix + b + suffix
}
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let options = MTLCompileOptions(); options.fastMathEnabled = true
let names = ["baseline", "prune", "transpose", "both", "broken"]
let sources = [source, variant(true,false), variant(false,true), variant(true,true), variant(true,false,true)]
let libraries = try sources.map { try device.makeLibrary(source: $0, options: options) }
var pipelines: [[MTLComputePipelineState]] = []
for library in libraries {
    pipelines.append(try ["online_attention_flash_pass_bq1_512_8", "online_attention_flash_pass_512_8"].map {
        try device.makeComputePipelineState(function: library.makeFunction(name: $0)!)
    })
}
var rng: UInt32 = 0x3724c01
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: max(bytes,4), options: .storageModeShared)! }
func fill(_ b: MTLBuffer, _ count: Int, _ scale: Float) {
    let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count {
        rng = rng &* 1664525 &+ 1013904223
        let f = (Float(Int32(bitPattern:rng)) / Float(Int32.max)) * scale
        p[i] = Float16(f).bitPattern
    }
}
func bytes(_ b: MTLBuffer) -> Data { Data(bytes:b.contents(),count:b.length) }
func differs(_ a: Data, _ b: Data, width: Int) -> Int {
    precondition(a.count == b.count)
    return a.withUnsafeBytes { ar in b.withUnsafeBytes { br in
        var n=0
        if width == 4 { let x=ar.bindMemory(to:UInt32.self), y=br.bindMemory(to:UInt32.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        else { let x=ar.bindMemory(to:UInt16.self), y=br.bindMemory(to:UInt16.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        return n
    } }
}
func median(_ x: [Double]) -> Double { let s=x.sorted(); return (s[(s.count-1)/2]+s[s.count/2])/2 }
var failures = 0, cases = 0
func fixture(_ k: Int, _ q: Int, _ bq: Int, _ window: UInt32, _ rotation: Int, _ mode: String, _ timing: Bool) throws {
    let qh=32, kh=4, d=512
    let query=buffer(q*qh*d*2), key=buffer(k*kh*d*2), value=buffer(k*kh*d*2)
    let qp=buffer(q*4), kp=buffer(k*4), out=buffer(q*qh*d*2), state=buffer(q*qh*(d+2)*4)
    fill(query,q*qh*d,1.8); fill(key,k*kh*d,0.107); fill(value,k*kh*d,1.8)
    if mode == "flipzero" {
        let qa=query.contents().bindMemory(to:UInt16.self,capacity:q*qh*d)
        let ka=key.contents().bindMemory(to:UInt16.self,capacity:k*kh*d)
        let va=value.contents().bindMemory(to:UInt16.self,capacity:k*kh*d)
        for i in 0..<q*qh*d { qa[i]=Float16(1).bitPattern }
        for i in 0..<k*kh*d { ka[i]=Float16(i/(kh*d)==128 ? 10:0).bitPattern; va[i]=Float16(i/(kh*d)==128 ? -0.0 : (i/(kh*d)==256 ? 0:-1)).bitPattern }
    }
    let pos=kp.contents().bindMemory(to:UInt32.self,capacity:k)
    for i in 0..<k { pos[i]=UInt32((i+rotation)%k) }
    let qpos=qp.contents().bindMemory(to:UInt32.self,capacity:q)
    for i in 0..<q {
        qpos[i]=mode == "dead" ? UInt32(k+4096+i) : UInt32(max(0,k-q)+i)
    }
    var params:[UInt32]=[UInt32(q),UInt32(qh),UInt32(kh),UInt32(d),UInt32(k),Float(1).bitPattern,window,0,0,0,0]
    func run(_ arm: Int, _ raw: Bool, _ capture: Bool = true) -> (Data,Double) {
        memset(out.contents(),0x55,out.length); memset(state.contents(),0x55,state.length)
        params[4]=UInt32(raw ? k+64:k); params[10]=UInt32(raw ? k:0)
        let cb=queue.makeCommandBuffer()!, ce=cb.makeComputeCommandEncoder()!
        ce.setComputePipelineState(pipelines[arm][bq-1])
        for (i,b) in [query,key,value,qp,kp,out,state].enumerated() { ce.setBuffer(b,offset:0,index:i) }
        params.withUnsafeBytes { ce.setBytes($0.baseAddress!,length:$0.count,index:7) }
        ce.dispatchThreadgroups(MTLSize(width:((q+bq-1)/bq)*kh,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
        ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed, "GPU error \(String(describing:cb.error))")
        return (capture ? bytes(raw ? state:out):Data(),(cb.gpuEndTime-cb.gpuStartTime)*1000)
    }
    for raw in [false,true] {
        let baseline=run(0,raw).0
        for arm in 1...3 {
            let actual=run(arm,raw).0, count=differs(baseline,actual,width:raw ? 4:2)
            print("EXACT k=\(k) q=\(q) bq=\(bq) w=\(window) rot=\(rotation) mode=\(mode) raw=\(raw) arm=\(names[arm]) differences=\(count)")
            failures += count; cases += 1
        }
        if mode != "dead" && rotation == 0 && k == 65 {
            let count=differs(baseline,run(4,raw).0,width:raw ? 4:2)
            precondition(count>0,"mutation was not detected")
            print("MUTATION skipped live first tile raw=\(raw) differences=\(count)")
        }
    }
    if timing {
        for arm in 0...3 { _=run(arm,false,false) }
        for arm in 1...3 {
            var a:[Double]=[], b:[Double]=[], gains:[Double]=[]
            for _ in 0..<10 {
                let a0=run(0,false,false).1, b0=run(arm,false,false).1, b1=run(arm,false,false).1, a1=run(0,false,false).1
                a += [a0,a1]; b += [b0,b1]; gains.append(100*(1-(b0+b1)/(a0+a1)))
            }
            print("TIMING k=\(k) q=\(q) bq=\(bq) arm=\(names[arm]) A_ms=\(median(a)) A_range=\(a.min()!)-\(a.max()!) B_ms=\(median(b)) B_range=\(b.min()!)-\(b.max()!) median_gain_pct=\(median(gains)) gain_range=\(gains.min()!)-\(gains.max()!) wins=\(gains.filter{$0>0}.count)/10")
        }
        var aa:[Double]=[]
        for _ in 0..<10 { let x=run(0,false,false).1, y=run(0,false,false).1; aa.append(100*(1-y/x)) }
        print("AA k=\(k) q=\(q) median_pct=\(median(aa)) range=\(aa.min()!)-\(aa.max()!)")
    }
}
for bq in [1,2] { try fixture(257,3,bq,0,0,"flipzero",false) }
print("EDGE differences=\(failures)")

```

## qk_probe

```swift
import Foundation
import Metal
setvbuf(stdout, nil, _IOLBF, 0)

let root = "/Users/zayaantaha/coding/kaplumba"
let source = try String(contentsOfFile: root + "/crates/kernels/src/attention.metal", encoding: .utf8)
let a = source.range(of: "static void attention_prefill_flash_body(")!.lowerBound
let z = source.range(of: "#define KAPLUMBA_FA_FLASH(")!.lowerBound
let prefix = String(source[..<a]), body = String(source[a..<z]), suffix = String(source[z...])
func replace(_ text: String, _ old: String, _ new: String) -> String {
    precondition(text.components(separatedBy: old).count == 2, "anchor count: \(old.prefix(50))")
    return text.replacingOccurrences(of: old, with: new)
}
let tileAnchor = "    for (uint base = range_begin; base < range_end; base += TILE) {"
let skip = """
        bool any_live = false;
        const uint pidx0 = base + 2u * lane;
        const uint pidx1 = pidx0 + 1u;
        const uint pk0 = pidx0 < range_end ? key_positions[pidx0] : 0u;
        const uint pk1 = pidx1 < range_end ? key_positions[pidx1] : 0u;
        #pragma unroll
        for (uint pb = 0u; pb < uint(BQ); ++pb) {
            if (q0 + pb >= params.queries) continue;
            const uint pq = query_positions[q0 + pb];
            any_live |= pidx0 < range_end && pk0 <= pq
                && (params.window == 0u || pq - pk0 < params.window);
            any_live |= pidx1 < range_end && pk1 <= pq
                && (params.window == 0u || pq - pk1 < params.window);
        }
        const bool tile_live = simd_any(any_live);
"""
let oldStage = """
        threadgroup half *qdst = qstage + (b * uint(NSG) + sg) * uint(HEAD_DIM);
        for (uint c = lane * 8u; c < uint(HEAD_DIM); c += 256u) {
            *reinterpret_cast<threadgroup uint4 *>(qdst + c) =
                *reinterpret_cast<const device uint4 *>(qsrc + c);
        }
"""
let newStage = """
        for (uint c = lane; c < uint(HEAD_DIM); c += 32u) {
            qstage[(b * uint(HEAD_DIM) + c) * uint(NSG) + sg] = qsrc[c];
        }
"""
func variant(_ pruning: Bool, _ transpose: Bool, _ broken: Bool = false) -> String {
    var b = body
    if pruning { b = replace(b, tileAnchor, tileAnchor + "\n" + skip) }
    if transpose {
        b = replace(b, oldStage, newStage)
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + d8 * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8 + 8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + (d8 + 8) * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
    }
    if pruning {
        b = replace(b, "        // ---- QK: simdgroup", "        if (tile_live) {\n        // ---- QK: simdgroup")
        b = replace(b, "        threadgroup_barrier(mem_flags::mem_threadgroup);\n\n        // ---- online softmax: simdgroup", "        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n\n        // ---- online softmax: simdgroup")
    }
    if broken { b = replace(b, "const bool tile_live = simd_any(any_live);", "const bool tile_live = simd_any(any_live) && base != range_begin;") }
    return prefix + b + suffix
}
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let options = MTLCompileOptions(); options.fastMathEnabled = true
let names = ["baseline", "prune", "transpose", "both", "broken"]
let sources = [source, variant(true,false), variant(false,true), variant(true,true), variant(true,false,true)]
let libraries = try sources.map { try device.makeLibrary(source: $0, options: options) }
var pipelines: [[MTLComputePipelineState]] = []
for library in libraries {
    pipelines.append(try ["online_attention_flash_pass_bq1_512_8", "online_attention_flash_pass_512_8"].map {
        try device.makeComputePipelineState(function: library.makeFunction(name: $0)!)
    })
}
var rng: UInt32 = 0x3724c01
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: max(bytes,4), options: .storageModeShared)! }
func fill(_ b: MTLBuffer, _ count: Int, _ scale: Float) {
    let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count {
        rng = rng &* 1664525 &+ 1013904223
        let f = (Float(Int32(bitPattern:rng)) / Float(Int32.max)) * scale
        p[i] = Float16(f).bitPattern
    }
}
func bytes(_ b: MTLBuffer) -> Data { Data(bytes:b.contents(),count:b.length) }
func differs(_ a: Data, _ b: Data, width: Int) -> Int {
    precondition(a.count == b.count)
    return a.withUnsafeBytes { ar in b.withUnsafeBytes { br in
        var n=0
        if width == 4 { let x=ar.bindMemory(to:UInt32.self), y=br.bindMemory(to:UInt32.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        else { let x=ar.bindMemory(to:UInt16.self), y=br.bindMemory(to:UInt16.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        return n
    } }
}
func median(_ x: [Double]) -> Double { let s=x.sorted(); return (s[(s.count-1)/2]+s[s.count/2])/2 }
var failures = 0, cases = 0
func fixture(_ k: Int, _ q: Int, _ bq: Int, _ window: UInt32, _ rotation: Int, _ mode: String, _ timing: Bool) throws {
    let qh=32, kh=4, d=512
    let query=buffer(q*qh*d*2), key=buffer(k*kh*d*2), value=buffer(k*kh*d*2)
    let qp=buffer(q*4), kp=buffer(k*4), out=buffer(q*qh*d*2), state=buffer(q*qh*(d+2)*4)
    fill(query,q*qh*d,1.8); fill(key,k*kh*d,0.107); fill(value,k*kh*d,1.8)
    let pos=kp.contents().bindMemory(to:UInt32.self,capacity:k)
    for i in 0..<k { pos[i]=UInt32((i+rotation)%k) }
    let qpos=qp.contents().bindMemory(to:UInt32.self,capacity:q)
    for i in 0..<q {
        qpos[i]=mode == "dead" ? UInt32(k+4096+i) : UInt32(max(0,k-q)+i)
    }
    var params:[UInt32]=[UInt32(q),UInt32(qh),UInt32(kh),UInt32(d),UInt32(k),Float(1).bitPattern,window,0,0,0,0]
    func run(_ arm: Int, _ raw: Bool, _ capture: Bool = true) -> (Data,Double) {
        memset(out.contents(),0x55,out.length); memset(state.contents(),0x55,state.length)
        params[4]=UInt32(raw ? k+64:k); params[10]=UInt32(raw ? k:0)
        let cb=queue.makeCommandBuffer()!, ce=cb.makeComputeCommandEncoder()!
        ce.setComputePipelineState(pipelines[arm][bq-1])
        for (i,b) in [query,key,value,qp,kp,out,state].enumerated() { ce.setBuffer(b,offset:0,index:i) }
        params.withUnsafeBytes { ce.setBytes($0.baseAddress!,length:$0.count,index:7) }
        ce.dispatchThreadgroups(MTLSize(width:((q+bq-1)/bq)*kh,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
        ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed, "GPU error \(String(describing:cb.error))")
        return (capture ? bytes(raw ? state:out):Data(),(cb.gpuEndTime-cb.gpuStartTime)*1000)
    }
    for raw in [false,true] {
        let baseline=run(0,raw).0
        for arm in 1...3 {
            let actual=run(arm,raw).0, count=differs(baseline,actual,width:raw ? 4:2)
            print("EXACT k=\(k) q=\(q) bq=\(bq) w=\(window) rot=\(rotation) mode=\(mode) raw=\(raw) arm=\(names[arm]) differences=\(count)")
            failures += count; cases += 1
        }
        if mode != "dead" && rotation == 0 && k == 65 {
            let count=differs(baseline,run(4,raw).0,width:raw ? 4:2)
            precondition(count>0,"mutation was not detected")
            print("MUTATION skipped live first tile raw=\(raw) differences=\(count)")
        }
    }
    if timing {
        for arm in 0...3 { _=run(arm,false,false) }
        for arm in 1...3 {
            var a:[Double]=[], b:[Double]=[], gains:[Double]=[]
            for _ in 0..<10 {
                let a0=run(0,false,false).1, b0=run(arm,false,false).1, b1=run(arm,false,false).1, a1=run(0,false,false).1
                a += [a0,a1]; b += [b0,b1]; gains.append(100*(1-(b0+b1)/(a0+a1)))
            }
            print("TIMING k=\(k) q=\(q) bq=\(bq) arm=\(names[arm]) A_ms=\(median(a)) A_range=\(a.min()!)-\(a.max()!) B_ms=\(median(b)) B_range=\(b.min()!)-\(b.max()!) median_gain_pct=\(median(gains)) gain_range=\(gains.min()!)-\(gains.max()!) wins=\(gains.filter{$0>0}.count)/10")
        }
        var aa:[Double]=[]
        for _ in 0..<10 { let x=run(0,false,false).1, y=run(0,false,false).1; aa.append(100*(1-y/x)) }
        print("AA k=\(k) q=\(q) median_pct=\(median(aa)) range=\(aa.min()!)-\(aa.max()!)")
    }
}
for bq in [1,2] {
    for k in [1,7,8,31,63,64,65,127,129,257] { try fixture(k,3,bq,0,0,"normal",false) }
    try fixture(257,5,bq,65,93,"normal",false)
    try fixture(257,5,bq,64,0,"dead",false)
}
precondition(failures == 0,"exactness failed: \(failures) elements")
print("CORRECTNESS comparisons=\(cases) zero differences; mutation detected")
for (k,bq) in [(1024,1),(12288,1),(16384,2),(20480,2)] { try fixture(k,1024,bq,0,0,"normal",true) }
precondition(failures == 0,"large-shape exactness failed: \(failures)")

```

## BQ crossover comparison

```swift
import Foundation
import Metal
setvbuf(stdout, nil, _IOLBF, 0)

let root = "/Users/zayaantaha/coding/kaplumba"
let source = try String(contentsOfFile: root + "/crates/kernels/src/attention.metal", encoding: .utf8)
let a = source.range(of: "static void attention_prefill_flash_body(")!.lowerBound
let z = source.range(of: "#define KAPLUMBA_FA_FLASH(")!.lowerBound
let prefix = String(source[..<a]), body = String(source[a..<z]), suffix = String(source[z...])
func replace(_ text: String, _ old: String, _ new: String) -> String {
    precondition(text.components(separatedBy: old).count == 2, "anchor count: \(old.prefix(50))")
    return text.replacingOccurrences(of: old, with: new)
}
let tileAnchor = "    for (uint base = range_begin; base < range_end; base += TILE) {"
let skip = """
        bool any_live = false;
        const uint pidx0 = base + 2u * lane;
        const uint pidx1 = pidx0 + 1u;
        const uint pk0 = pidx0 < range_end ? key_positions[pidx0] : 0u;
        const uint pk1 = pidx1 < range_end ? key_positions[pidx1] : 0u;
        #pragma unroll
        for (uint pb = 0u; pb < uint(BQ); ++pb) {
            if (q0 + pb >= params.queries) continue;
            const uint pq = query_positions[q0 + pb];
            any_live |= pidx0 < range_end && pk0 <= pq
                && (params.window == 0u || pq - pk0 < params.window);
            any_live |= pidx1 < range_end && pk1 <= pq
                && (params.window == 0u || pq - pk1 < params.window);
        }
        if (!simd_any(any_live)) continue;
"""
let oldStage = """
        threadgroup half *qdst = qstage + (b * uint(NSG) + sg) * uint(HEAD_DIM);
        for (uint c = lane * 8u; c < uint(HEAD_DIM); c += 256u) {
            *reinterpret_cast<threadgroup uint4 *>(qdst + c) =
                *reinterpret_cast<const device uint4 *>(qsrc + c);
        }
"""
let newStage = """
        for (uint c = lane; c < uint(HEAD_DIM); c += 32u) {
            qstage[(b * uint(HEAD_DIM) + c) * uint(NSG) + sg] = qsrc[c];
        }
"""
func variant(_ pruning: Bool, _ transpose: Bool, _ broken: Bool = false) -> String {
    var b = body
    if pruning { b = replace(b, tileAnchor, tileAnchor + "\n" + skip) }
    if transpose {
        b = replace(b, oldStage, newStage)
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + d8 * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
        b = replace(b, "qstage + (b * uint(NSG)) * uint(HEAD_DIM) + d8 + 8,\n                                       HEAD_DIM, ulong2(0, 0), true);", "qstage + b * uint(NSG) * uint(HEAD_DIM) + (d8 + 8) * uint(NSG),\n                                       NSG, ulong2(0, 0), false);")
    }
    if broken { b = replace(b, "if (!simd_any(any_live)) continue;", "if (base == range_begin || !simd_any(any_live)) continue;") }
    return prefix + b + suffix
}
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let options = MTLCompileOptions(); options.fastMathEnabled = true
let names = ["baseline", "prune", "transpose", "both", "broken"]
let sources = [source]
let libraries = try sources.map { try device.makeLibrary(source: $0, options: options) }
var pipelines: [[MTLComputePipelineState]] = []
for library in libraries {
    pipelines.append(try ["online_attention_flash_pass_bq1_512_8", "online_attention_flash_pass_512_8"].map {
        try device.makeComputePipelineState(function: library.makeFunction(name: $0)!)
    })
}
var rng: UInt32 = 0x3724c01
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: max(bytes,4), options: .storageModeShared)! }
func fill(_ b: MTLBuffer, _ count: Int, _ scale: Float) {
    let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count {
        rng = rng &* 1664525 &+ 1013904223
        let f = (Float(Int32(bitPattern:rng)) / Float(Int32.max)) * scale
        p[i] = Float16(f).bitPattern
    }
}
func bytes(_ b: MTLBuffer) -> Data { Data(bytes:b.contents(),count:b.length) }
func differs(_ a: Data, _ b: Data, width: Int) -> Int {
    precondition(a.count == b.count)
    return a.withUnsafeBytes { ar in b.withUnsafeBytes { br in
        var n=0
        if width == 4 { let x=ar.bindMemory(to:UInt32.self), y=br.bindMemory(to:UInt32.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        else { let x=ar.bindMemory(to:UInt16.self), y=br.bindMemory(to:UInt16.self); for i in x.indices { if x[i] != y[i] { n += 1 } } }
        return n
    } }
}
func median(_ x: [Double]) -> Double { let s=x.sorted(); return (s[(s.count-1)/2]+s[s.count/2])/2 }
var failures = 0, cases = 0
func fixture(_ k: Int, _ q: Int, _ bq: Int, _ window: UInt32, _ rotation: Int, _ mode: String, _ timing: Bool) throws {
    let qh=32, kh=4, d=512
    let query=buffer(q*qh*d*2), key=buffer(k*kh*d*2), value=buffer(k*kh*d*2)
    let qp=buffer(q*4), kp=buffer(k*4), out=buffer(q*qh*d*2), state=buffer(q*qh*(d+2)*4)
    fill(query,q*qh*d,1.8); fill(key,k*kh*d,0.107); fill(value,k*kh*d,1.8)
    if mode == "flipzero" {
        let qa=query.contents().bindMemory(to:UInt16.self,capacity:q*qh*d)
        let ka=key.contents().bindMemory(to:UInt16.self,capacity:k*kh*d)
        let va=value.contents().bindMemory(to:UInt16.self,capacity:k*kh*d)
        for i in 0..<q*qh*d { qa[i]=Float16(1).bitPattern }
        for i in 0..<k*kh*d { ka[i]=Float16(i/(kh*d)==128 ? 10:0).bitPattern; va[i]=Float16(i/(kh*d)==128 ? -0.0 : (i/(kh*d)==256 ? 0:-1)).bitPattern }
    }
    let pos=kp.contents().bindMemory(to:UInt32.self,capacity:k)
    for i in 0..<k { pos[i]=UInt32((i+rotation)%k) }
    let qpos=qp.contents().bindMemory(to:UInt32.self,capacity:q)
    for i in 0..<q {
        qpos[i]=mode == "dead" ? UInt32(k+4096+i) : UInt32(max(0,k-q)+i)
    }
    var params:[UInt32]=[UInt32(q),UInt32(qh),UInt32(kh),UInt32(d),UInt32(k),Float(1).bitPattern,window,0,0,0,0]
    var selected_bq=1
    func run(_ arm: Int, _ raw: Bool, _ capture: Bool = true) -> (Data,Double) {
        memset(out.contents(),0x55,out.length); memset(state.contents(),0x55,state.length)
        params[4]=UInt32(raw ? k+64:k); params[10]=UInt32(raw ? k:0)
        let cb=queue.makeCommandBuffer()!, ce=cb.makeComputeCommandEncoder()!
        ce.setComputePipelineState(pipelines[arm][selected_bq-1])
        for (i,b) in [query,key,value,qp,kp,out,state].enumerated() { ce.setBuffer(b,offset:0,index:i) }
        params.withUnsafeBytes { ce.setBytes($0.baseAddress!,length:$0.count,index:7) }
        ce.dispatchThreadgroups(MTLSize(width:((q+selected_bq-1)/selected_bq)*kh,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
        ce.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed, "GPU error \(String(describing:cb.error))")
        return (capture ? bytes(raw ? state:out):Data(),(cb.gpuEndTime-cb.gpuStartTime)*1000)
    }
    for raw in [false,true] {
        selected_bq=1; let a=run(0,raw).0
        selected_bq=2; let b=run(0,raw).0
        let count=differs(a,b,width:raw ? 4:2)
        print("EXACT BQ1_vs_BQ2 K=\(k) Q=\(q) raw=\(raw) mode=\(mode) differences=\(count)")
        precondition(count == 0,"BQ changed outputs")
    }
    if timing {
        var a:[Double]=[], b:[Double]=[], gains:[Double]=[]
        for _ in 0..<10 {
            selected_bq=2; let a0=run(0,false,false).1
            selected_bq=1; let b0=run(0,false,false).1, b1=run(0,false,false).1
            selected_bq=2; let a1=run(0,false,false).1
            a += [a0,a1]; b += [b0,b1]; gains.append(100*(1-(b0+b1)/(a0+a1)))
        }
        print("TIMING K=\(k) Q=\(q) BQ2_ms=\(median(a)) range=\(a.min()!)-\(a.max()!) BQ1_ms=\(median(b)) range=\(b.min()!)-\(b.max()!) gain_pct=\(median(gains)) range=\(gains.min()!)-\(gains.max()!) wins=\(gains.filter{$0>0}.count)/10")
    }
}
for k in [1,7,8,31,63,64,65,127,129,257] { try fixture(k,3,1,0,0,"normal",false) }
try fixture(257,5,1,65,93,"normal",false)
try fixture(257,5,1,64,0,"dead",false)
try fixture(257,3,1,0,0,"flipzero",false)
for k in [12288,16384,20480] { try fixture(k,1024,1,0,0,"normal",true) }

```

Sweep replaces the final key list with [1024,2048,4096,8192].
