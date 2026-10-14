# Second audit standalone sources

Extract these Markdown fences to `/tmp/kaplumba-second-audit/`. They are temporary experimental code, not project implementation. Rebuild with `swiftc -O NAME.swift -o NAME`; call GPU executables through `scripts/gpuq try -- NAME "$PWD"` (mma_gate takes no root argument). CPU proof `--sabotage` runs must fail. Interpret explicit REJECT and reference-mode labels; several rejected probes exit0 after printing all failing fixtures.

## layout_proof.swift

```swift
import Foundation
let sabotage=CommandLine.arguments.contains("--sabotage")
func reference(_ w:[UInt32],_ start:Int)->UInt32{var v:UInt32=0;for i in 0..<16{let p=(start+i)%768;v=(v<<1)|((w[p/32]>>UInt32(31-p%32))&1)};return v}
var comparisons=0,union=Set<Int>()
for l in 0..<32{let start=((l*8+1)*3+752)%768;for i in 0..<37{union.insert((start+i)%768)}}
precondition(union.count==768);print("WINDOW_UNION unique_ring_bits=\(union.count); 37 per lane, not 37 across all lanes")
for bit in 0..<768{var w=[UInt32](repeating:0,count:24);w[bit/32]=UInt32(1)<<UInt32(31-bit%32);var b=[UInt8](repeating:0,count:100);for i in 0..<96{let p=(755+8*i)%768;var byte:UInt8=0;for j in 0..<8{let q=(p+j)%768;byte=(byte<<1)|UInt8((w[q/32]>>UInt32(31-q%32))&1)};b[i]=byte};for i in 0..<4{b[96+i]=sabotage ? 0:b[i]};for l in 0..<32{let j=3*l,H=(UInt32(b[j])<<24)|(UInt32(b[j+1])<<16)|(UInt32(b[j+2])<<8)|UInt32(b[j+3]),L=UInt32(b[j+4])<<24;for i in 0..<8{let got=i<6 ? (H>>UInt32(16-3*i))&65535:(i==6 ? ((H<<2)|(L>>30))&65535:((H<<5)|(L>>27))&65535);let ref=reference(w,755+24*l+3*i);if got != ref{print("FAIL padding bit=\(bit) lane=\(l) state=\(i) expected=\(ref) got=\(got)");exit(1)};comparisons+=1}}}
print("PASS rotated byte layout independent basis comparisons=\(comparisons)")

```

## byte_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
func makeHelper(_ scalar:Bool)->String {
 var s=helper.replacingOccurrences(of:"extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8])",with:"extract_bytes_\(scalar ? "scalar":"packed")(const device uint* t, uint lane, thread float v[8])")
 let high=scalar ? "(uint(b[0])<<24)|(uint(b[1])<<16)|(uint(b[2])<<8)|uint(b[3])":"as_type<uint>(uchar4(*(const device packed_uchar4*)b).wzyx)"
 s=s.replacingOccurrences(of:"const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;",with:"const device uchar* b=(const device uchar*)t+3u*lane; const uint A_hi=\(high), A_lo=uint(b[4])<<24u;")
 return s
}
func makeKernel(_ scalar:Bool)->String {
 let h="extract_bytes_\(scalar ? "scalar":"packed")";var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"byte_\(scalar ? "scalar":"packed")").replacingOccurrences(of:"constexpr uint WORDS = RING / 32u;",with:"constexpr uint WORDS = 25u;")
 s=s.replacingOccurrences(of:"            const uint w[01]_[01]_0 = [^;]+;\n",with:"",options:.regularExpression)
 s=s.replacingOccurrences(of:"            const uint a0_[01] = [^;]+;\n",with:"",options:.regularExpression)
 for (a,b) in [("w0_0","t0_0"),("w1_0","t1_0"),("w0_1","t0_1"),("w1_1","t1_1")] {s=s.replacingOccurrences(of:"extract_v_mcg_32(\(a)_0, \(a)_1, sh0, rsh0, v);",with:"\(h)(\(b), lane, v);")}
 s=s.replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"\(h)(t0_0,lane,v_0);").replacingOccurrences(of:"extract_v_mcg_32(a0_1, a1_1, sh0, rsh0, v_1);",with:"\(h)(t0_1,lane,v_1);")
 precondition(!s.contains("extract_v_mcg_32("));return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let packed=makeKernel(false),scalar=makeKernel(true),bad=packed.replacingOccurrences(of:"byte_packed",with:"byte_bad").replacingOccurrences(of:"extract_bytes_packed(t0_0, lane, v);",with:"extract_bytes_packed(t0_0, lane, v); v[0]+=1.0f;").replacingOccurrences(of:"extract_bytes_packed(t0_0,lane,v_0);",with:"extract_bytes_packed(t0_0,lane,v_0); v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+makeHelper(false)+makeHelper(true)+body+clone+packed+scalar+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/byte_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","byte_packed","byte_scalar","byte_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()};repack(old[a],new[a],tiles)}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<5).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer((arm<2 ? old:new)[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<5{_=run(arm,1)};var differences=[Int](repeating:0,count:5),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<5{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[4][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<64{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## half_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
func makeHelper(_ kind:String)->String {
 var s=helper.replacingOccurrences(of:"extract_v_mcg_32(",with:"extract_\(kind)(")
 for group in [0,1] {
 let c="c\(group)",start=group*4
 let original="half2 h\(start) = as_type<half2>(\(c).x), h\(start+1) = as_type<half2>(\(c).y), h\(start+2) = as_type<half2>(\(c).z), h\(start+3) = as_type<half2>(\(c).w);\n    v[\(start)] = float(h\(start).x + h\(start).y); v[\(start+1)] = float(h\(start+1).x + h\(start+1).y); v[\(start+2)] = float(h\(start+2).x + h\(start+2).y); v[\(start+3)] = float(h\(start+3).x + h\(start+3).y);"
 var replacement=""
 if kind=="half4" {
 replacement="half2 a\(group)=as_type<half2>(\(c).x), b\(group)=as_type<half2>(\(c).y), d\(group)=as_type<half2>(\(c).z), e\(group)=as_type<half2>(\(c).w); half4 z\(group)=half4(a\(group).x,b\(group).x,d\(group).x,e\(group).x)+half4(a\(group).y,b\(group).y,d\(group).y,e\(group).y); float4 f\(group)=float4(z\(group));v[\(start)]=f\(group).x;v[\(start+1)]=f\(group).y;v[\(start+2)]=f\(group).z;v[\(start+3)]=f\(group).w;"
 } else if kind=="half2" {
 replacement="half4 a\(group)=as_type<half4>(\(c).xy), b\(group)=as_type<half4>(\(c).zw); float2 f\(group)=float2(a\(group).xz+a\(group).yw), g\(group)=float2(b\(group).xz+b\(group).yw);v[\(start)]=f\(group).x;v[\(start+1)]=f\(group).y;v[\(start+2)]=g\(group).x;v[\(start+3)]=g\(group).y;"
 } else {
 replacement="half4 a\(group)=as_type<half4>(\(c).xy), b\(group)=as_type<half4>(\(c).zw); half4 z\(group)=half4(a\(group).xz,b\(group).xz)+half4(a\(group).yw,b\(group).yw);v[\(start)]=float(z\(group).x);v[\(start+1)]=float(z\(group).y);v[\(start+2)]=float(z\(group).z);v[\(start+3)]=float(z\(group).w);"
 }
 precondition(s.contains(original));s=s.replacingOccurrences(of:original,with:replacement)
 }
 return s
}
let kinds=["half4","half2","half4swizzle"]
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let variants=kinds.map{kind in body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(kind)").replacingOccurrences(of:"extract_v_mcg_32(",with:"extract_\(kind)(")}
let bad=variants[0].replacingOccurrences(of:"probe_half4",with:"probe_bad").replacingOccurrences(of:"extract_half4(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_half4(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_half4(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_half4(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+kinds.map{makeHelper($0)}.joined()+body+clone+variants.joined()+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/half_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_half4","probe_half2","probe_half4swizzle","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<6).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<6{_=run(arm,1)};var differences=[Int](repeating:0,count:6),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<6{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[5][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3,4] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<64{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## descriptor_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let bad=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+body+bad
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts),f=lib.makeFunction(name:"linear_gemv_ishizuki_k3_fused2_2col")!
let names=["default","max256","max256_multiple","max512_multiple","max1024_multiple","bad"]
var ps=[try d.makeComputePipelineState(function:f)]
for (max,multiple) in [(256,false),(256,true),(512,true),(1024,true)] {
 let descriptor=MTLComputePipelineDescriptor();descriptor.computeFunction=f;descriptor.maxTotalThreadsPerThreadgroup=max;descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth=multiple
 let p=try d.makeComputePipelineState(descriptor:descriptor,options:[],reflection:nil);ps.append(p)
}
let bd=MTLComputePipelineDescriptor();bd.computeFunction=lib.makeFunction(name:"probe_bad")!;bd.maxTotalThreadsPerThreadgroup=256;bd.threadGroupSizeIsMultipleOfThreadExecutionWidth=true;ps.append(try d.makeComputePipelineState(descriptor:bd,options:[],reflection:nil))
for i in 0..<ps.count{print("PIPELINE \(names[i]) max=\(ps[i].maxTotalThreadsPerThreadgroup) width=\(ps[i].threadExecutionWidth)")}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<6).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<6{_=run(arm,1)};var differences=[Int](repeating:0,count:6),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<6{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[5][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(badDiff>0)
 if K<1000{continue}
 for arm in [1,2,3,4] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<64{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## grid_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba",fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8),helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:"#include <metal_stdlib>\nusing namespace metal;\n"+helper+body,options:opts),ps=try d.makeComputePipelineState(function:lib.makeFunction(name:"linear_gemv_ishizuki_k3_fused2_2col")!)
let K=5376,N=21504,bytes=K*N*3/8,shape:[UInt32]=[5376,21504,21504,5376]
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let w=(0..<2).map{_ in d.makeBuffer(length:bytes,options:.storageModeShared)!};for b in w{let p=b.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=rnd()}}
let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
let out=(0..<3).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}}
func run(_ grid:Int,_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps);for a in 0..<2{e.setBuffer(w[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:grid,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
for grid in [20,40,80,160,240,320,480,640,960,2688] {
 _=run(1344,0,1);_=run(grid,1,1)
 // A real buffer-binding sabotage: the alternate up input is wrongly pointed at gate input.
 let badShape:[UInt32]=[5376,21504,21504,0];let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps);for a in 0..<2{e.setBuffer(w[a],offset:0,index:a);e.setBuffer(out[2][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);badShape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};e.dispatchThreadgroups(MTLSize(width:grid,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1));e.endEncoding();cb.commit();cb.waitUntilCompleted()
 var diff=0,bad=0;for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{if p[0][i] != p[1][i]{diff+=1};if p[1][i] != p[2][i]{bad+=1}}}
 print("CHECK grid=\(grid) raw_diff=\(diff)/\(2*N) wrong_input_diff=\(bad)");precondition(diff==0 && bad>0)
 for _ in 0..<64{_=run(1344,0,4);_=run(grid,1,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]()
 for _ in 0..<16{let a=run(1344,0,4),b=run(grid,1,4),c=run(grid,1,4),z=run(1344,0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(1344,0,4),b=run(1344,0,4),c=run(1344,0,4),z=run(1344,0,4);aa.append(100*((a+z)/(b+c)-1))}
 print("TIMING grid=\(grid) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")
}

```

## mma_gate.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba",fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
let shader="""
#include <metal_stdlib>
using namespace metal;
kernel void scalar(const device half* A [[buffer(0)]],const device half* B [[buffer(1)]],device float* C [[buffer(2)]],uint gid [[thread_position_in_grid]]) {
 uint t=gid/64u,r=(gid%64u)/8u,c=gid%8u;
 const device half* a=A+t*64u+r*8u;const device half* b=B+t*64u+c;
 C[gid]=float(a[0])*float(b[0])+float(a[1])*float(b[8])+float(a[2])*float(b[16])+float(a[3])*float(b[24]);
}
kernel void mma(const device half* A [[buffer(0)]],const device half* B [[buffer(1)]],device float* C [[buffer(2)]],uint tg [[threadgroup_position_in_grid]]) {
 simdgroup_half8x8 a,b;simdgroup_float8x8 c(0.0f);
 simdgroup_load(a,A+tg*64u,8u);simdgroup_load(b,B+tg*64u,8u);
 simdgroup_multiply_accumulate(c,a,b,c);simdgroup_store(c,C+tg*64u,8u);
}
kernel void mma_bad(const device half* A [[buffer(0)]],const device half* B [[buffer(1)]],device float* C [[buffer(2)]],uint tg [[threadgroup_position_in_grid]]) {
 simdgroup_half8x8 a,b;simdgroup_float8x8 c(0.0f);
 simdgroup_load(a,A+tg*64u,8u);simdgroup_load(b,B+tg*64u,8u);
 simdgroup_multiply_accumulate(c,a,a,c);simdgroup_store(c,C+tg*64u,8u);
}
kernel void bad(const device half* A [[buffer(0)]],const device half* B [[buffer(1)]],device float* C [[buffer(2)]],uint gid [[thread_position_in_grid]]) {
 uint t=gid/64u,r=(gid%64u)/8u,c=gid%8u;const device half* a=A+t*64u+r*8u;const device half* b=B+t*64u+c;
 C[gid]=float(a[0])*float(b[0])+float(a[1])*float(b[8])+float(a[2])*float(b[16])+float(a[3])*float(b[24])+1.0f;
}
"""
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:shader,options:opts),ps=try ["scalar","mma","mma_bad"].map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
let count=2048,entries=count*64,a=d.makeBuffer(length:entries*2,options:.storageModeShared)!,b=d.makeBuffer(length:entries*2,options:.storageModeShared)!,out=(0..<3).map{_ in d.makeBuffer(length:entries*4,options:.storageModeShared)!}
var seed:UInt64=0x987654321abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let ap=a.contents().bindMemory(to:UInt16.self,capacity:entries),bp=b.contents().bindMemory(to:UInt16.self,capacity:entries)
for t in 0..<count{for i in 0..<64{let k=i%8;ap[t*64+i]=k<4 ? UInt16(truncatingIfNeeded:(rnd()&0x83ff)|((rnd()%20+1)<<10)):0;let row=i/8,s=rnd()&65535,p=s &* 0xCBAC1FED,bits=0x3b603b60 ^ (p&0x8fff8fff);let val=Float16(bitPattern:UInt16(truncatingIfNeeded:bits))+Float16(bitPattern:UInt16(truncatingIfNeeded:bits>>16));bp[t*64+i]=row<4 ? val.bitPattern:0}}
for arm in 0..<3{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);e.setBuffer(a,offset:0,index:0);e.setBuffer(b,offset:0,index:1);e.setBuffer(out[arm],offset:0,index:2);if arm>0{e.dispatchThreadgroups(MTLSize(width:count,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))}else{e.dispatchThreads(MTLSize(width:entries,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed)}
let p=out.map{$0.contents().bindMemory(to:UInt32.self,capacity:entries)};var diff=0,bad=0;for i in 0..<entries{if p[0][i] != p[1][i]{if diff<3{print("MISMATCH index=\(i) scalar=\(Float(bitPattern:p[0][i])) mma=\(Float(bitPattern:p[1][i]))")};diff+=1};if p[0][i] != p[2][i]{bad+=1}}
print("FOUR_TERM_DOT raw_differences=\(diff)/\(entries) mutation_differences=\(bad)");precondition(bad>0);if diff>0{print("REJECT raw identity; no throughput claim")}

```

## mma_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let dotHelper="""
static inline float2 dot_mma(float p0,float p1,float p2,float p3,thread float v[8],threadgroup half* A,threadgroup half* B,threadgroup float* C,uint lane) {
 uint g=lane&3u,n=lane>>2u;
 B[(4u*g+0u)*16u+n]=half(v[0]);B[(4u*g+1u)*16u+n]=half(v[1]);B[(4u*g+2u)*16u+n]=half(v[2]);B[(4u*g+3u)*16u+n]=half(v[3]);
 B[(4u*g+0u)*16u+n+8u]=half(v[4]);B[(4u*g+1u)*16u+n+8u]=half(v[5]);B[(4u*g+2u)*16u+n+8u]=half(v[6]);B[(4u*g+3u)*16u+n+8u]=half(v[7]);
 if(lane<4u){A[g*16u+4u*g+0u]=half(p0);A[g*16u+4u*g+1u]=half(p1);A[g*16u+4u*g+2u]=half(p2);A[g*16u+4u*g+3u]=half(p3);}
 simdgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_half8x8 a0,a1,b00,b01,b10,b11;simdgroup_float8x8 c0(0.0f),c1(0.0f);
 simdgroup_load(a0,A,16u);simdgroup_load(a1,A+8u,16u);simdgroup_load(b00,B,16u);simdgroup_load(b01,B+8u,16u);simdgroup_load(b10,B+128u,16u);simdgroup_load(b11,B+136u,16u);
 simdgroup_multiply_accumulate(c0,a0,b00,c0);simdgroup_multiply_accumulate(c1,a0,b01,c1);
 simdgroup_multiply_accumulate(c0,a1,b10,c0);simdgroup_multiply_accumulate(c1,a1,b11,c1);
 simdgroup_store(c0,C,16u);simdgroup_store(c1,C+8u,16u);simdgroup_barrier(mem_flags::mem_threadgroup);
 return float2(C[g*16u+n],C[g*16u+n+8u]);
}
"""
var candidate=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_mma")
candidate=candidate.replacingOccurrences(of:"threadgroup float red[2][SG][16];",with:"threadgroup float red[2][SG][16]; threadgroup half aa[SG][128],bb[SG][256];threadgroup float cc[SG][128];for(uint i=lane;i<128u;i+=32u)aa[sg][i]=half(0);simdgroup_barrier(mem_flags::mem_threadgroup);")
let regex=try NSRegularExpression(pattern:"(extract_v_mcg_32\\([^\\n]+, (v(?:_[01])?)\\);)\\n            (acc[0-9_]+) \\+= ([^;]+);\\n            (acc[0-9_]+) \\+= ([^;]+);")
let ns=candidate as NSString,matches=regex.matches(in:candidate,range:NSRange(location:0,length:ns.length));precondition(matches.count==6)
for m in matches.reversed(){let statement=ns.substring(with:m.range(at:1)),v=ns.substring(with:m.range(at:2)),acc0=ns.substring(with:m.range(at:3)),expr=ns.substring(with:m.range(at:4)),acc1=ns.substring(with:m.range(at:5));let pp=try NSRegularExpression(pattern:"p[0-9]+ ");let exprNS=expr as NSString;let params=pp.matches(in:expr,range:NSRange(location:0,length:exprNS.length)).map{exprNS.substring(with:$0.range).trimmingCharacters(in:.whitespaces)};precondition(params.count==4);let replacement=statement+"\n            {float2 dots=dot_mma(\(params.joined(separator:",")),\(v),aa[sg],bb[sg],cc[sg],lane);\(acc0)+=dots.x;\(acc1)+=dots.y;}";candidate.replaceSubrange(Range(m.range,in:candidate)!,with:replacement)}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let bad=candidate.replacingOccurrences(of:"probe_mma",with:"probe_bad").replacingOccurrences(of:";acc0_0+=dots.x;",with:";dots.x+=1.0f;acc0_0+=dots.x;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+dotHelper+body+clone+candidate+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/mma_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_mma","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<4).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<4{_=run(arm,1)};var differences=[Int](repeating:0,count:4),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<4{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[3][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<44{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## mma_carry_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let dotHelper="""
static inline float2 dot_mma(float p0,float p1,float p2,float p3,thread float v[8],float carry0,float carry1,threadgroup half* A,threadgroup half* B,threadgroup float* C,uint lane) {
 uint g=lane&3u,n=lane>>2u;
 B[(4u*g+0u)*16u+n]=half(v[0]);B[(4u*g+1u)*16u+n]=half(v[1]);B[(4u*g+2u)*16u+n]=half(v[2]);B[(4u*g+3u)*16u+n]=half(v[3]);
 B[(4u*g+0u)*16u+n+8u]=half(v[4]);B[(4u*g+1u)*16u+n+8u]=half(v[5]);B[(4u*g+2u)*16u+n+8u]=half(v[6]);B[(4u*g+3u)*16u+n+8u]=half(v[7]);
 if(lane<4u){A[g*16u+4u*g+0u]=half(p0);A[g*16u+4u*g+1u]=half(p1);A[g*16u+4u*g+2u]=half(p2);A[g*16u+4u*g+3u]=half(p3);}
 C[g*16u+n]=carry0;C[g*16u+n+8u]=carry1;simdgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_half8x8 a0,a1,b00,b01,b10,b11;simdgroup_float8x8 c0(0.0f),c1(0.0f);
 simdgroup_load(c0,C,16u);simdgroup_load(c1,C+8u,16u);simdgroup_load(a0,A,16u);simdgroup_load(a1,A+8u,16u);simdgroup_load(b00,B,16u);simdgroup_load(b01,B+8u,16u);simdgroup_load(b10,B+128u,16u);simdgroup_load(b11,B+136u,16u);
 simdgroup_multiply_accumulate(c0,a0,b00,c0);simdgroup_multiply_accumulate(c1,a0,b01,c1);
 simdgroup_multiply_accumulate(c0,a1,b10,c0);simdgroup_multiply_accumulate(c1,a1,b11,c1);
 simdgroup_store(c0,C,16u);simdgroup_store(c1,C+8u,16u);simdgroup_barrier(mem_flags::mem_threadgroup);
 return float2(C[g*16u+n],C[g*16u+n+8u]);
}
"""
var candidate=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_mma_carry")
candidate=candidate.replacingOccurrences(of:"threadgroup float red[2][SG][16];",with:"threadgroup float red[2][SG][16]; threadgroup half aa[SG][128],bb[SG][256];threadgroup float cc[SG][128];for(uint i=lane;i<128u;i+=32u)aa[sg][i]=half(0);simdgroup_barrier(mem_flags::mem_threadgroup);")
let regex=try NSRegularExpression(pattern:"(extract_v_mcg_32\\([^\\n]+, (v(?:_[01])?)\\);)\\n            (acc[0-9_]+) \\+= ([^;]+);\\n            (acc[0-9_]+) \\+= ([^;]+);")
let ns=candidate as NSString,matches=regex.matches(in:candidate,range:NSRange(location:0,length:ns.length));precondition(matches.count==6)
for m in matches.reversed(){let statement=ns.substring(with:m.range(at:1)),v=ns.substring(with:m.range(at:2)),acc0=ns.substring(with:m.range(at:3)),expr=ns.substring(with:m.range(at:4)),acc1=ns.substring(with:m.range(at:5));let pp=try NSRegularExpression(pattern:"p[0-9]+ ");let exprNS=expr as NSString;let params=pp.matches(in:expr,range:NSRange(location:0,length:exprNS.length)).map{exprNS.substring(with:$0.range).trimmingCharacters(in:.whitespaces)};precondition(params.count==4);let replacement=statement+"\n            {float2 dots=dot_mma(\(params.joined(separator:",")),\(v),\(acc0),\(acc1),aa[sg],bb[sg],cc[sg],lane);\(acc0)=dots.x;\(acc1)=dots.y;}";candidate.replaceSubrange(Range(m.range,in:candidate)!,with:replacement)}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let bad=candidate.replacingOccurrences(of:"probe_mma_carry",with:"probe_bad").replacingOccurrences(of:";acc0_0=dots.x;",with:";dots.x+=1.0f;acc0_0=dots.x;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+dotHelper+body+clone+candidate+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/mma_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_mma_carry","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<4).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<4{_=run(arm,1)};var differences=[Int](repeating:0,count:4),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<4{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[3][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<44{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## mma_permutation_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let dotHelper="""
static inline float2 dot_mma(float p0,float p1,float p2,float p3,thread float v[8],float carry0,float carry1,threadgroup half* A,threadgroup half* B,threadgroup float* C,uint lane) {
 uint g=lane&3u,n=lane>>2u;
 B[(4u*g+0u)*16u+n]=half(v[0]);B[(4u*g+1u)*16u+n]=half(v[1]);B[(4u*g+2u)*16u+n]=half(v[2]);B[(4u*g+3u)*16u+n]=half(v[3]);
 B[(4u*g+0u)*16u+n+8u]=half(v[4]);B[(4u*g+1u)*16u+n+8u]=half(v[5]);B[(4u*g+2u)*16u+n+8u]=half(v[6]);B[(4u*g+3u)*16u+n+8u]=half(v[7]);
 if(lane<4u){A[g*16u+4u*g+0u]=half(p0);A[g*16u+4u*g+1u]=half(p1);A[g*16u+4u*g+2u]=half(p2);A[g*16u+4u*g+3u]=half(p3);}
 C[g*16u+n]=carry0;C[g*16u+n+8u]=carry1;simdgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_half8x8 a0,a1,b00,b01,b10,b11;simdgroup_float8x8 c0(0.0f),c1(0.0f);
 simdgroup_load(c0,C,16u);simdgroup_load(c1,C+8u,16u);simdgroup_load(a0,A,16u);simdgroup_load(a1,A+8u,16u);simdgroup_load(b00,B,16u);simdgroup_load(b01,B+8u,16u);simdgroup_load(b10,B+128u,16u);simdgroup_load(b11,B+136u,16u);
 simdgroup_multiply_accumulate(c0,a0,b00,c0);simdgroup_multiply_accumulate(c1,a0,b01,c1);
 simdgroup_multiply_accumulate(c0,a1,b10,c0);simdgroup_multiply_accumulate(c1,a1,b11,c1);
 simdgroup_store(c0,C,16u);simdgroup_store(c1,C+8u,16u);simdgroup_barrier(mem_flags::mem_threadgroup);
 return float2(C[g*16u+n],C[g*16u+n+8u]);
}
"""
var candidate=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_mma_carry")
candidate=candidate.replacingOccurrences(of:"threadgroup float red[2][SG][16];",with:"threadgroup float red[2][SG][16]; threadgroup half aa[SG][128],bb[SG][256];threadgroup float cc[SG][128];for(uint i=lane;i<128u;i+=32u)aa[sg][i]=half(0);simdgroup_barrier(mem_flags::mem_threadgroup);")
let regex=try NSRegularExpression(pattern:"(extract_v_mcg_32\\([^\\n]+, (v(?:_[01])?)\\);)\\n            (acc[0-9_]+) \\+= ([^;]+);\\n            (acc[0-9_]+) \\+= ([^;]+);")
let ns=candidate as NSString,matches=regex.matches(in:candidate,range:NSRange(location:0,length:ns.length));precondition(matches.count==6)
for m in matches.reversed(){let statement=ns.substring(with:m.range(at:1)),v=ns.substring(with:m.range(at:2)),acc0=ns.substring(with:m.range(at:3)),expr=ns.substring(with:m.range(at:4)),acc1=ns.substring(with:m.range(at:5));let pp=try NSRegularExpression(pattern:"p[0-9]+ ");let exprNS=expr as NSString;let params=pp.matches(in:expr,range:NSRange(location:0,length:exprNS.length)).map{exprNS.substring(with:$0.range).trimmingCharacters(in:.whitespaces)};precondition(params.count==4);let replacement=statement+"\n            {float2 dots=dot_mma(\(params.joined(separator:",")),\(v),\(acc0),\(acc1),aa[sg],bb[sg],cc[sg],lane);\(acc0)=dots.x;\(acc1)=dots.y;}";candidate.replaceSubrange(Range(m.range,in:candidate)!,with:replacement)}
func permutations(_ a:[Int])->[[Int]]{a.isEmpty ? [[]]:a.flatMap{x in permutations(a.filter{$0 != x}).map{[x]+$0}}}
let orders=permutations([0,1,2,3]);var helpers=[String](),bodies=[String]()
for (index,order) in orders.enumerated(){var h=dotHelper.replacingOccurrences(of:"dot_mma(",with:"dot_mma_\(index)(")
 for i in 0..<4{h=h.replacingOccurrences(of:"(4u*g+\(i)u)",with:"(4u*g+POSITION\(i))").replacingOccurrences(of:"g*16u+4u*g+\(i)u",with:"g*16u+4u*g+POSITION\(i)")}
 for i in 0..<4{h=h.replacingOccurrences(of:"POSITION\(i)",with:"\(order[i])u")}
 helpers.append(h);bodies.append(candidate.replacingOccurrences(of:"probe_mma_carry",with:"probe_perm_\(index)").replacingOccurrences(of:"dot_mma(",with:"dot_mma_\(index)("))
}
let bad=bodies[0].replacingOccurrences(of:"probe_perm_0",with:"probe_bad").replacingOccurrences(of:";acc0_0=dots.x;",with:";dots.x+=1.0f;acc0_0=dots.x;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+helpers.joined()+body+bodies.joined()+bad
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col"]+(0..<24).map{"probe_perm_\($0)"}+["probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<26{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(256,256),(592,256)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<26).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<26{_=run(arm,1)};var differences=[Int](repeating:0,count:26),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<26{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[1][i] != p[25][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");for i in 0..<24{print("ORDER \(orders[i]) diffs=\(differences[i+1])") };precondition(badDiff>0)
 if K<1000{continue}
 for arm in [2] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<264{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## prefetch_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
func variant(_ xPrefetch:Bool)->String {
 let suffix=xPrefetch ? "weights_x":"weights";var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(suffix)")
 let prefix="""
        uint qw[8];
        if (tk < k_unroll_end) {
            qw[0]=col0[(tk+0u)*stride+j0];qw[1]=col0[(tk+0u)*stride+j1];qw[2]=col0[(tk+1u)*stride+j0];qw[3]=col0[(tk+1u)*stride+j1];
            qw[4]=col1[(tk+0u)*stride+j0];qw[5]=col1[(tk+0u)*stride+j1];qw[6]=col1[(tk+1u)*stride+j0];qw[7]=col1[(tk+1u)*stride+j1];
        }
"""
 s=s.replacingOccurrences(of:"        for (; tk < k_unroll_end; tk += step) {",with:prefix+"\n        for (; tk < k_unroll_end; tk += step) {")
 let loads="""
            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];
            const uint w0_1_0 = t0_1[j0], w0_1_1 = t0_1[j1];
            const uint w1_1_0 = t1_1[j0], w1_1_1 = t1_1[j1];
"""
 let prefetch="""
            const uint w0_0_0=qw[0],w0_0_1=qw[1],w1_0_0=qw[2],w1_0_1=qw[3],w0_1_0=qw[4],w0_1_1=qw[5],w1_1_0=qw[6],w1_1_1=qw[7];
            const uint next=tk+step;
            if(next<k_unroll_end) {
                qw[0]=col0[(next+0u)*stride+j0];qw[1]=col0[(next+0u)*stride+j1];qw[2]=col0[(next+1u)*stride+j0];qw[3]=col0[(next+1u)*stride+j1];
                qw[4]=col1[(next+0u)*stride+j0];qw[5]=col1[(next+0u)*stride+j1];qw[6]=col1[(next+1u)*stride+j0];qw[7]=col1[(next+1u)*stride+j1];
            }
"""
 precondition(s.contains(loads));s=s.replacingOccurrences(of:loads,with:prefetch)
 if xPrefetch {
  let xinit="""
        half qx[8];if(tk<k_unroll_end){const device half* f=x_cur+tk*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];}
"""
  s=s.replacingOccurrences(of:"        uint qw[8];",with:xinit+"\n        uint qw[8];")
  s=s.replacingOccurrences(of:"const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);",with:"const float p00=float(qx[0]),p01=float(qx[1]),p02=float(qx[2]),p03=float(qx[3]);").replacingOccurrences(of:"const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);",with:"const float p10=float(qx[4]),p11=float(qx[5]),p12=float(qx[6]),p13=float(qx[7]);")
  s=s.replacingOccurrences(of:"if(next<k_unroll_end) {",with:"if(next<k_unroll_end) {const device half* f=x_cur+next*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];")
 }
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone"),weights=variant(false),weightsX=variant(true)
let bad=weights.replacingOccurrences(of:"probe_weights",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+body+clone+weights+weightsX+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/prefetch_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_weights","probe_weights_x","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<5).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<5{_=run(arm,1)};var differences=[Int](repeating:0,count:5),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<5{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[4][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<54{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## prefetch_strict_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
func variant(_ xPrefetch:Bool)->String {
 let suffix=xPrefetch ? "weights_x":"weights";var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(suffix)")
 let prefix="""
        uint qw[8];
        if (tk < k_unroll_end) {
            qw[0]=col0[(tk+0u)*stride+j0];qw[1]=col0[(tk+0u)*stride+j1];qw[2]=col0[(tk+1u)*stride+j0];qw[3]=col0[(tk+1u)*stride+j1];
            qw[4]=col1[(tk+0u)*stride+j0];qw[5]=col1[(tk+0u)*stride+j1];qw[6]=col1[(tk+1u)*stride+j0];qw[7]=col1[(tk+1u)*stride+j1];
        }
"""
 s=s.replacingOccurrences(of:"        for (; tk < k_unroll_end; tk += step) {",with:prefix+"\n        for (; tk < k_unroll_end; tk += step) {")
 let loads="""
            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];
            const uint w0_1_0 = t0_1[j0], w0_1_1 = t0_1[j1];
            const uint w1_1_0 = t1_1[j0], w1_1_1 = t1_1[j1];
"""
 let prefetch="""
            const uint w0_0_0=qw[0],w0_0_1=qw[1],w1_0_0=qw[2],w1_0_1=qw[3],w0_1_0=qw[4],w0_1_1=qw[5],w1_1_0=qw[6],w1_1_1=qw[7];
            const uint next=tk+step;
            if(next<k_unroll_end) {
                qw[0]=col0[(next+0u)*stride+j0];qw[1]=col0[(next+0u)*stride+j1];qw[2]=col0[(next+1u)*stride+j0];qw[3]=col0[(next+1u)*stride+j1];
                qw[4]=col1[(next+0u)*stride+j0];qw[5]=col1[(next+0u)*stride+j1];qw[6]=col1[(next+1u)*stride+j0];qw[7]=col1[(next+1u)*stride+j1];
            }
"""
 precondition(s.contains(loads));s=s.replacingOccurrences(of:loads,with:prefetch)
 if xPrefetch {
  let xinit="""
        half qx[8];if(tk<k_unroll_end){const device half* f=x_cur+tk*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];}
"""
  s=s.replacingOccurrences(of:"        uint qw[8];",with:xinit+"\n        uint qw[8];")
  s=s.replacingOccurrences(of:"const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);",with:"const float p00=float(qx[0]),p01=float(qx[1]),p02=float(qx[2]),p03=float(qx[3]);").replacingOccurrences(of:"const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);",with:"const float p10=float(qx[4]),p11=float(qx[5]),p12=float(qx[6]),p13=float(qx[7]);")
  s=s.replacingOccurrences(of:"if(next<k_unroll_end) {",with:"if(next<k_unroll_end) {const device half* f=x_cur+next*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];")
 }
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone"),weights=variant(false),weightsX=variant(true)
let bad=weights.replacingOccurrences(of:"probe_weights",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+body+clone+weights+weightsX+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/prefetch_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=false
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_weights","probe_weights_x","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<5).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<5{_=run(arm,1)};var differences=[Int](repeating:0,count:5),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<5{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[4][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<54{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## fast_math_control.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
func variant(_ xPrefetch:Bool)->String {
 let suffix=xPrefetch ? "weights_x":"weights";var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(suffix)")
 let prefix="""
        uint qw[8];
        if (tk < k_unroll_end) {
            qw[0]=col0[(tk+0u)*stride+j0];qw[1]=col0[(tk+0u)*stride+j1];qw[2]=col0[(tk+1u)*stride+j0];qw[3]=col0[(tk+1u)*stride+j1];
            qw[4]=col1[(tk+0u)*stride+j0];qw[5]=col1[(tk+0u)*stride+j1];qw[6]=col1[(tk+1u)*stride+j0];qw[7]=col1[(tk+1u)*stride+j1];
        }
"""
 s=s.replacingOccurrences(of:"        for (; tk < k_unroll_end; tk += step) {",with:prefix+"\n        for (; tk < k_unroll_end; tk += step) {")
 let loads="""
            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];
            const uint w0_1_0 = t0_1[j0], w0_1_1 = t0_1[j1];
            const uint w1_1_0 = t1_1[j0], w1_1_1 = t1_1[j1];
"""
 let prefetch="""
            const uint w0_0_0=qw[0],w0_0_1=qw[1],w1_0_0=qw[2],w1_0_1=qw[3],w0_1_0=qw[4],w0_1_1=qw[5],w1_1_0=qw[6],w1_1_1=qw[7];
            const uint next=tk+step;
            if(next<k_unroll_end) {
                qw[0]=col0[(next+0u)*stride+j0];qw[1]=col0[(next+0u)*stride+j1];qw[2]=col0[(next+1u)*stride+j0];qw[3]=col0[(next+1u)*stride+j1];
                qw[4]=col1[(next+0u)*stride+j0];qw[5]=col1[(next+0u)*stride+j1];qw[6]=col1[(next+1u)*stride+j0];qw[7]=col1[(next+1u)*stride+j1];
            }
"""
 precondition(s.contains(loads));s=s.replacingOccurrences(of:loads,with:prefetch)
 if xPrefetch {
  let xinit="""
        half qx[8];if(tk<k_unroll_end){const device half* f=x_cur+tk*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];}
"""
  s=s.replacingOccurrences(of:"        uint qw[8];",with:xinit+"\n        uint qw[8];")
  s=s.replacingOccurrences(of:"const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);",with:"const float p00=float(qx[0]),p01=float(qx[1]),p02=float(qx[2]),p03=float(qx[3]);").replacingOccurrences(of:"const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);",with:"const float p10=float(qx[4]),p11=float(qx[5]),p12=float(qx[6]),p13=float(qx[7]);")
  s=s.replacingOccurrences(of:"if(next<k_unroll_end) {",with:"if(next<k_unroll_end) {const device half* f=x_cur+next*16u+r0;qx[0]=f[0];qx[1]=f[1];qx[2]=f[8];qx[3]=f[9];qx[4]=f[16];qx[5]=f[17];qx[6]=f[24];qx[7]=f[25];")
 }
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone"),weights=variant(false),weightsX=variant(true)
let bad=weights.replacingOccurrences(of:"probe_weights",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+body+clone+weights+weightsX+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/prefetch_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=false
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_weights","probe_weights_x","probe_bad"]
var ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
let fastOptions=MTLCompileOptions();fastOptions.fastMathEnabled=true
let fastLib=try d.makeLibrary(source:"#include <metal_stdlib>\nusing namespace metal;\n"+helper+body,options:fastOptions)
ps[1]=try d.makeComputePipelineState(function:fastLib.makeFunction(name:"linear_gemv_ishizuki_k3_fused2_2col")!)
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<5).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<5{_=run(arm,1)};var differences=[Int](repeating:0,count:5),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<5{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[4][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(badDiff>0)
 print("FAST_VS_STRICT raw_differences=\(differences[1])/\(2*N)");if K<1000{continue}
 for arm in [2,3] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<54{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## mma_strict_control.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let dotHelper="""
static inline float2 dot_mma(float p0,float p1,float p2,float p3,thread float v[8],threadgroup half* A,threadgroup half* B,threadgroup float* C,uint lane) {
 uint g=lane&3u,n=lane>>2u;
 B[(4u*g+0u)*16u+n]=half(v[0]);B[(4u*g+1u)*16u+n]=half(v[1]);B[(4u*g+2u)*16u+n]=half(v[2]);B[(4u*g+3u)*16u+n]=half(v[3]);
 B[(4u*g+0u)*16u+n+8u]=half(v[4]);B[(4u*g+1u)*16u+n+8u]=half(v[5]);B[(4u*g+2u)*16u+n+8u]=half(v[6]);B[(4u*g+3u)*16u+n+8u]=half(v[7]);
 if(lane<4u){A[g*16u+4u*g+0u]=half(p0);A[g*16u+4u*g+1u]=half(p1);A[g*16u+4u*g+2u]=half(p2);A[g*16u+4u*g+3u]=half(p3);}
 simdgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_half8x8 a0,a1,b00,b01,b10,b11;simdgroup_float8x8 c0(0.0f),c1(0.0f);
 simdgroup_load(a0,A,16u);simdgroup_load(a1,A+8u,16u);simdgroup_load(b00,B,16u);simdgroup_load(b01,B+8u,16u);simdgroup_load(b10,B+128u,16u);simdgroup_load(b11,B+136u,16u);
 simdgroup_multiply_accumulate(c0,a0,b00,c0);simdgroup_multiply_accumulate(c1,a0,b01,c1);
 simdgroup_multiply_accumulate(c0,a1,b10,c0);simdgroup_multiply_accumulate(c1,a1,b11,c1);
 simdgroup_store(c0,C,16u);simdgroup_store(c1,C+8u,16u);simdgroup_barrier(mem_flags::mem_threadgroup);
 return float2(C[g*16u+n],C[g*16u+n+8u]);
}
"""
var candidate=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_mma")
candidate=candidate.replacingOccurrences(of:"threadgroup float red[2][SG][16];",with:"threadgroup float red[2][SG][16]; threadgroup half aa[SG][128],bb[SG][256];threadgroup float cc[SG][128];for(uint i=lane;i<128u;i+=32u)aa[sg][i]=half(0);simdgroup_barrier(mem_flags::mem_threadgroup);")
let regex=try NSRegularExpression(pattern:"(extract_v_mcg_32\\([^\\n]+, (v(?:_[01])?)\\);)\\n            (acc[0-9_]+) \\+= ([^;]+);\\n            (acc[0-9_]+) \\+= ([^;]+);")
let ns=candidate as NSString,matches=regex.matches(in:candidate,range:NSRange(location:0,length:ns.length));precondition(matches.count==6)
for m in matches.reversed(){let statement=ns.substring(with:m.range(at:1)),v=ns.substring(with:m.range(at:2)),acc0=ns.substring(with:m.range(at:3)),expr=ns.substring(with:m.range(at:4)),acc1=ns.substring(with:m.range(at:5));let pp=try NSRegularExpression(pattern:"p[0-9]+ ");let exprNS=expr as NSString;let params=pp.matches(in:expr,range:NSRange(location:0,length:exprNS.length)).map{exprNS.substring(with:$0.range).trimmingCharacters(in:.whitespaces)};precondition(params.count==4);let replacement=statement+"\n            {float2 dots=dot_mma(\(params.joined(separator:",")),\(v),aa[sg],bb[sg],cc[sg],lane);\(acc0)+=dots.x;\(acc1)+=dots.y;}";candidate.replaceSubrange(Range(m.range,in:candidate)!,with:replacement)}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let bad=candidate.replacingOccurrences(of:"probe_mma",with:"probe_bad").replacingOccurrences(of:";acc0_0+=dots.x;",with:";dots.x+=1.0f;acc0_0+=dots.x;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+dotHelper+body+clone+candidate+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/mma_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_mma","probe_bad"]
var ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
let strictOptions=MTLCompileOptions();strictOptions.fastMathEnabled=false
let strictLib=try d.makeLibrary(source:"#include <metal_stdlib>\nusing namespace metal;\n"+helper+body,options:strictOptions)
ps[1]=try d.makeComputePipelineState(function:strictLib.makeFunction(name:"linear_gemv_ishizuki_k3_fused2_2col")!)
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<4).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<4{_=run(arm,1)};var differences=[Int](repeating:0,count:4),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<4{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[3][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(badDiff>0);var strictDiff=0,halfDiff=0;for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{if p[1][i] != p[2][i]{strictDiff+=1};if Float16(Float(bitPattern:p[0][i])).bitPattern != Float16(Float(bitPattern:p[2][i])).bitPattern{halfDiff+=1}}};print("MMA_VS_STRICT raw_differences=\(strictDiff) current_rounded_fp16_differences=\(halfDiff)")
 if K<1000{continue}
 for arm in [2] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<44{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## quad_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let kinds=["quad_static","quad_dynamic","simd_static","simd_dynamic"]
func makePair(_ kind:String)->String {
 let prefix=kind.hasPrefix("quad") ? "quad":"simd",dynamic=kind.hasSuffix("dynamic")
 let shuffle=dynamic ? "uint other=\(prefix)_shuffle_xor(W,(local==1u)?3u:1u);uint a=(local==3u)?other:W,b=(local==3u)?W:other;":"uint next=\(prefix)_shuffle_down(W,1u),prev=\(prefix)_shuffle_up(W,1u);uint a=(local==3u)?prev:W,b=(local==3u)?W:next;"
 return "inline uint2 pair_\(kind)(const device uint* t,uint lane){uint local=lane&3u,word=3u*(lane>>2u)+local+23u;word=word>=24u?word-24u:word;uint W=t[word];\(shuffle)return uint2(a,b);}\n"
}
func variant(_ kind:String)->String {
 var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(kind)")
 for (name,pointer) in [("w0_0","t0_0"),("w1_0","t1_0"),("w0_1","t0_1"),("w1_1","t1_1")] {
  s=s.replacingOccurrences(of:"const uint \(name)_0 = \(pointer)[j0], \(name)_1 = \(pointer)[j1];",with:"uint2 q_\(name)=pair_\(kind)(\(pointer),lane);const uint \(name)_0=q_\(name).x,\(name)_1=q_\(name).y;")
 }
 for n in [0,1]{s=s.replacingOccurrences(of:"const uint a0_\(n) = t0_\(n)[j0], a1_\(n) = t0_\(n)[j1];",with:"uint2 q_tail\(n)=pair_\(kind)(t0_\(n),lane);const uint a0_\(n)=q_tail\(n).x,a1_\(n)=q_tail\(n).y;")}
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone"),variants=kinds.map{variant($0)}
let bad=variants[0].replacingOccurrences(of:"probe_quad_static",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+kinds.map{makePair($0)}.joined()+body+clone+variants.joined()+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/quad_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone"]+kinds.map{"probe_\($0)"}+["probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<7).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<7{_=run(arm,1)};var differences=[Int](repeating:0,count:7),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<7{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[6][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3,4,5] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<74{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## quad_valid_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let kinds=["quad_static","quad_indexed","simd_static","simd_indexed"]
func makePair(_ kind:String)->String {
 let prefix=kind.hasPrefix("quad") ? "quad":"simd",dynamic=kind.hasSuffix("indexed")
 let shuffle=dynamic ? "uint target=(local==3u)?2u:local+1u;uint other=\(prefix)_shuffle(W,\(prefix=="simd" ? "(lane&~3u)+target":"target"));uint a=(local==3u)?other:W,b=(local==3u)?W:other;":"uint next=\(prefix)_shuffle_down(W,1u),prev=\(prefix)_shuffle_up(W,1u);uint a=(local==3u)?prev:W,b=(local==3u)?W:next;"
 return "inline uint2 pair_\(kind)(const device uint* t,uint lane){uint local=lane&3u,word=3u*(lane>>2u)+local+23u;word=word>=24u?word-24u:word;uint W=t[word];\(shuffle)return uint2(a,b);}\n"
}
func variant(_ kind:String)->String {
 var s=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(kind)")
 for (name,pointer) in [("w0_0","t0_0"),("w1_0","t1_0"),("w0_1","t0_1"),("w1_1","t1_1")] {
  s=s.replacingOccurrences(of:"const uint \(name)_0 = \(pointer)[j0], \(name)_1 = \(pointer)[j1];",with:"uint2 q_\(name)=pair_\(kind)(\(pointer),lane);const uint \(name)_0=q_\(name).x,\(name)_1=q_\(name).y;")
 }
 for n in [0,1]{s=s.replacingOccurrences(of:"const uint a0_\(n) = t0_\(n)[j0], a1_\(n) = t0_\(n)[j1];",with:"uint2 q_tail\(n)=pair_\(kind)(t0_\(n),lane);const uint a0_\(n)=q_tail\(n).x,a1_\(n)=q_tail\(n).y;")}
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone"),variants=kinds.map{variant($0)}
let bad=variants[1].replacingOccurrences(of:"probe_quad_indexed",with:"probe_bad").replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_v_mcg_32(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+kinds.map{makePair($0)}.joined()+body+clone+variants.joined()+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/quad_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone"]+kinds.map{"probe_\($0)"}+["probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<7).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<7{_=run(arm,1)};var differences=[Int](repeating:0,count:7),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<7{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[6][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3,4,5] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<74{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```

## quad_proof.swift

```swift
import Foundation
let bad=CommandLine.arguments.contains("--sabotage")
func reference(_ w:[UInt32],_ p:Int)->UInt32 {
 var result:UInt32=0
 for i in 0..<16 {let b=(p+i)%768;result=(result<<1)|((w[b/32]>>UInt32(31-b%32))&1)}
 return result
}
var checked=0
for bit in 0..<768 {
 var words=[UInt32](repeating:0,count:24)
 words[bit/32]=UInt32(1)<<UInt32(31-bit%32)
 var registers=[UInt32]()
 for lane in 0..<32 {let index=(3*(lane/4)+(lane%4)+23)%24;registers.append(words[index])}
 for lane in 0..<32 {
  let local=lane%4
  let target:Int=local==3 ? (bad ? 0:2):local+1
  let neighbor=registers[(lane/4)*4+target]
  let own=registers[lane]
  let a:UInt32=local==3 ? neighbor:own
  let b:UInt32=local==3 ? own:neighbor
  let position=755+24*lane
  let shift=UInt32(position%32)
  let high:UInt32=(a<<shift)|(b>>(32-shift))
  let low:UInt32=b<<shift
  for i in 0..<8 {
   let got:UInt32
   if i<6 {got=(high>>UInt32(16-3*i))&65535}
   else if i==6 {got=((high<<2)|(low>>30))&65535}
   else {got=((high<<5)|(low>>27))&65535}
   let expected=reference(words,position+3*i)
   if got != expected {print("FAIL neighbor bit=\(bit) lane=\(lane) state=\(i) expected=\(expected) got=\(got)");exit(1)}
   checked+=1
  }
 }
}
print("PASS one-word-per-lane indexed quad mapping; independent ring comparisons=\(checked)")

```

## extract_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),body=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let kinds=["bfe","ushort"]
func variantHelper(_ kind:String)->String {
 var s=helper.replacingOccurrences(of:"extract_v_mcg_32(",with:"extract_\(kind)(")
 if kind=="bfe" {for shift in [16,13,10,7,4,1]{s=s.replacingOccurrences(of:"(A_hi >> \(shift)) & 0xffffu",with:"extract_bits(A_hi,\(shift)u,16u)")}}
 else {
 let a="uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);"
 let b="uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);"
 precondition(s.contains(a) && s.contains(b))
 s=s.replacingOccurrences(of:a,with:"uint4 c0=uint4(ushort4(A_hi>>16,A_hi>>13,A_hi>>10,A_hi>>7));").replacingOccurrences(of:b,with:"uint4 c1=uint4(ushort4(A_hi>>4,A_hi>>1,(A_hi<<2)|(A_lo>>30),(A_hi<<5)|(A_lo>>27)));")
 }
 return s
}
let clone=body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_clone")
let variants=kinds.map{kind in body.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_\(kind)").replacingOccurrences(of:"extract_v_mcg_32(",with:"extract_\(kind)(")}
let bad=variants[0].replacingOccurrences(of:"probe_bfe",with:"probe_bad").replacingOccurrences(of:"extract_bfe(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_bfe(w0_0_0, w0_0_1, sh0, rsh0, v);v[0]+=1.0f;").replacingOccurrences(of:"extract_bfe(a0_0, a1_0, sh0, rsh0, v_0);",with:"extract_bfe(a0_0, a1_0, sh0, rsh0, v_0);v_0[0]+=1.0f;")
let text="#include <metal_stdlib>\nusing namespace metal;\n"+helper+kinds.map{variantHelper($0)}.joined()+body+clone+variants.joined()+bad
try text.write(toFile:"/tmp/kaplumba-second-audit/extract_probe.metal",atomically:true,encoding:.utf8)
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:text,options:opts)
let names=["linear_gemv_ishizuki_k3_fused2_2col","probe_clone","probe_bfe","probe_ushort","probe_bad"]
let ps=try names.map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
func repack(_ old:MTLBuffer,_ new:MTLBuffer,_ tiles:Int){let a=old.contents().bindMemory(to:UInt32.self,capacity:tiles*24),b=new.contents().bindMemory(to:UInt8.self,capacity:tiles*100);for t in 0..<tiles {for i in 0..<96 {let p=(755+8*i)%768,j=p/32,s=p%32;let H=(a[t*24+j]<<UInt32(s))|(a[t*24+(j+1)%24]>>UInt32(32-s));b[t*100+i]=UInt8(H>>24)};for i in 0..<4{b[t*100+96+i]=b[t*100+i]}}}
for (K,N) in [(16,64),(256,256),(592,256),(5376,21504)] {
 let tiles=K*N/256,old=(0..<2).map{_ in d.makeBuffer(length:tiles*96,options:.storageModeShared)!},new=(0..<2).map{_ in d.makeBuffer(length:tiles*100,options:.storageModeShared)!}
 for a in 0..<2{let p=old[a].contents().bindMemory(to:UInt32.self,capacity:tiles*24);for i in 0..<tiles*24{p[i]=rnd()}}
 let x=d.makeBuffer(length:K*4,options:.storageModeShared)!,xp=x.contents().bindMemory(to:UInt16.self,capacity:2*K);for i in 0..<2*K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<5).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}},shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(K)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);for a in 0..<2{e.setBuffer(old[a],offset:0,index:a);e.setBuffer(out[arm][a],offset:0,index:a+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for arm in 0..<5{_=run(arm,1)};var differences=[Int](repeating:0,count:5),badDiff=0
 for a in 0..<2{let p=out.map{$0[a].contents().bindMemory(to:UInt32.self,capacity:N)};for i in 0..<N{for arm in 1..<5{if p[0][i] != p[arm][i]{differences[arm]+=1}};if p[2][i] != p[4][i]{badDiff+=1}}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(differences) mutation_vs_clean=\(badDiff)");precondition(differences[1]==0 && badDiff>0)
 if K<1000{continue}
 for arm in [2,3] {if differences[arm] != 0{print("REJECT \(names[arm]): no timing");continue};for _ in 0..<54{_=run(0,4);_=run(arm,4)};var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]();for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))};for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))};print("TIMING \(names[arm]) A=\(median(at)) B=\(median(bt)) gain=\(median(g)) range=\(g.min()!)...\(g.max()!) AA=\(median(aa)) range=\(aa.min()!)...\(aa.max()!)");print("GAINS \(g)")}
}

```
