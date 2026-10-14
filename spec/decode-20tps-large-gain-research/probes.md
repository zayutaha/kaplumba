# Standalone experimental sources

These are documentation fences, not project implementation. Extract to scratch outside the repository. GPU tests read the pinned current source. All timings are synthetic; inspect raw identity gates before timing. Commands are in implementation_notes.md.

## codebook_analysis.swift

```swift
import Foundation
let args=Set(CommandLine.arguments.dropFirst())
let sabotage=args.contains("--sabotage")
let sabotageProduct=args.contains("--sabotage-product")
for s in UInt32(0)..<65536 {
 let expected=s &* 0xCBAC1FED, lowWide=s &* 0x1FED
 let low=UInt32(UInt16(truncatingIfNeeded:lowWide))
 let high=UInt32(UInt16(truncatingIfNeeded:(lowWide>>16)+(s &* (sabotageProduct ? 0xCBAD:0xCBAC))))
 let limb=low|(high<<16),m24=(s &* 0xAC1FED)&+((s &* 0xCB)<<24)
 if limb != expected || m24 != expected {print(String(format:"FAIL product state=%04x expected=%08x limbs=%08x mul24=%08x",s,expected,limb,m24));exit(1)}
}
print("PASS 16-bit limb and mul24 product equivalence: 65536/65536")
func value(_ s:UInt32)->Float {
 let p=s &* 0xCBAC1FED
 let bits:UInt32=(sabotage ? 0x3b603b61:0x3b603b60) ^ (p & 0x8fff8fff)
 let a=Float16(bitPattern:UInt16(truncatingIfNeeded:bits))
 let b=Float16(bitPattern:UInt16(truncatingIfNeeded:bits>>16))
 return Float(a+b)
}
func independentHalf(_ bits:UInt32)->Float {
 let sign:Float=(bits & 0x8000)==0 ? 1:-1
 let exp=Int((bits>>10)&31),mantissa=Float(bits & 1023)
 if exp==0{return sign*mantissa*pow(2,-24)}
 precondition(exp != 31)
 return sign*(1+mantissa/1024)*pow(2,Float(exp-15))
}
var values=[Int64](),distinct=Set<UInt32>(),maxAbs:Float=0
for s in UInt32(0)..<65536 {
 let p=s &* 0xCBAC1FED
 let lo=UInt32(0x3b60) ^ (p & 0x8fff), hi=UInt32(0x3b60) ^ ((p>>16)&0x8fff)
 let expected=Float(Float16(independentHalf(lo)+independentHalf(hi))),got=value(s)
 if got.bitPattern != expected.bitPattern { print(String(format:"FAIL state=%04x independent=%08x candidate=%08x",s,expected.bitPattern,got.bitPattern)); exit(1) }
 precondition(got.isFinite)
 let scaled=got*8192;precondition(scaled.rounded()==scaled)
 values.append(Int64(scaled));distinct.insert(got.bitPattern);maxAbs=max(maxAbs,abs(got))
}
func walsh(_ v:[Int64])->[Int64] {
 var a=v,step=1
 while step<a.count{if args.contains("--sabotage-walsh") && step==1 {step*=2;continue};var start=0;while start<a.count{for j in 0..<step{let x=a[start+j],y=a[start+j+step];a[start+j]=x+y;a[start+j+step]=x-y};start+=2*step};step*=2}
 return a
}
let affine=(0..<65536).map{idx in Int64(1)+(0..<16).reduce(Int64(0)){a,b in a+Int64(((idx>>b)&1)*(b+1))}}
// A known uniform binary-codebook positive control has exactly one DC and 16 bit-plane terms.
let control=walsh(affine),controlNonzero=control.filter{$0 != 0}.count
if controlNonzero != 17 {print("FAIL Walsh affine control: expected 17 nonzero coefficients, got \(controlNonzero)");exit(1)}
let spectrum=walsh(values),nz=spectrum.filter{$0 != 0}.count
var hist=[Int:Int]();for i in 0..<65536 where spectrum[i] != 0{hist[i.nonzeroBitCount,default:0]+=1}
print("PASS independent MCG reconstruction: 65536/65536; distinct fp32 values=\(distinct.count); max_abs=\(maxAbs)")
print("WALSH affine_nonzero=\(controlNonzero), mcg_nonzero=\(nz)/65536; degree_histogram=\(hist.sorted{$0.key<$1.key})")
let initial=1000.0/14.0,target=1000.0/20.0
print(String(format:"TARGET %.6fms -> %.6fms; must save %.6fms",initial,target,initial-target))
for fraction in [0.55,0.80,0.90,0.95]{let need=fraction/((14.0/20.0)-(1.0-fraction));print(String(format:"Amdahl accelerated_fraction=%.2f kernel_speedup_needed=%.6fx",fraction,need))}
for residual in [0.0,2.8,5.0,8.0]{let bandwidth=12.039487488/((target-residual)/1000);print(String(format:"12.039GB weights + %.1fms residual requires %.3fGB/s",residual,bandwidth))}

```

## ring_check.swift

```swift
import Foundation
let bad=CommandLine.arguments.contains("--sabotage")
func reference(_ w:[UInt32],_ start:Int)->UInt32 {var x:UInt32=0;for i in 0..<16 {let p=(start+i)%768;x=(x<<1)|((w[p/32]>>UInt32(31-p%32))&1)};return x}
func adapted(_ w:[UInt32],_ lane:Int,_ i:Int)->UInt32 {let p=((lane*8+1)*3+752)%768;let j=p/32,s=p%32;let a=w[j],b=w[bad && j==23 ? 23:(j+1)%24];let offset=s+(i/4)*12;let local=offset%32;let aa=offset<32 ? a:b;let bb=offset<32 ? b:0;let h=(aa<<UInt32(local))|(local==0 ? 0:bb>>UInt32(32-local));return(h>>UInt32(16-3*(i%4)))&65535}
var count=0
for bit in 0..<768 {var w=[UInt32](repeating:0,count:24);w[bit/32]=UInt32(1)<<UInt32(31-bit%32);for lane in 0..<32 {for i in 0..<8 {let start=(lane*8+1)*3+752+3*i;let ref=reference(w,start);let got=adapted(w,lane,i);if got != ref {print("FAIL bit=\(bit) lane=\(lane) state=\(i) expected=\(ref) got=\(got)");exit(1)};count+=1}}}
var w=[UInt32](repeating:0,count:24);w[0]=0x80000000
print("PASS independent MSB ring basis comparisons=\(count); all 32 lanes and 8 states; wrap sabotage=\(bad)")
print(String(format:"COUNTEREXAMPLE lane0 actual=%04x proposal_schedule=%04x",reference(w,755),reference(w,0)))
print("Actual shifts=[3,11,19,27]; contig4 unrolls four K tiles, eight states per lane")

```

## lut_probe.swift

```swift
import Foundation
import Metal
import Darwin

setbuf(stdout, nil)
guard CommandLine.arguments.count >= 2 else { fatalError("usage: lut_probe repository-root [--compile-only]") }
let root = CommandLine.arguments[1]
let compileOnly=CommandLine.arguments.contains("--compile-only")
let searchOrder=CommandLine.arguments.contains("--search-order")
let searchTree=CommandLine.arguments.contains("--search-tree")
let freezeReduction=CommandLine.arguments.contains("--freeze-reduction")
let timingRejected=CommandLine.arguments.contains("--timing-rejected")
let arith=CommandLine.arguments.contains("--arith")
let pipeline=CommandLine.arguments.contains("--pipeline")
let kapHome = ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd = open(kapHome+"/gpu.lock", O_RDWR|O_CREAT, mode_t(0o600))
guard compileOnly || (fd >= 0 && flock(fd, LOCK_EX|LOCK_NB) == 0) else { print("GPU busy"); exit(75) }
defer { if !compileOnly {flock(fd,LOCK_UN)};close(fd) }
func slice(_ s:String,_ a:String,_ b:String)->String { let x=s.range(of:a)!.lowerBound; let y=s.range(of:b,range:x..<s.endIndex)!.lowerBound; return String(s[x..<y]) }
let source = try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let baseline = slice(source,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
let originalHelper = slice(source,"static inline void extract_v_mcg_32(","// Scalar MCG path")
let stateHelpers = """
inline uint state32(uint wa,uint wb,uint s,uint r,uint i) {
 uint H=(wa<<s)|(wb>>r), L=wb<<s;
 if(i<6u) return (H>>(16u-3u*i))&65535u;
 if(i==6u) return ((H<<2u)|(L>>30u))&65535u;
 return ((H<<5u)|(L>>27u))&65535u;
}
inline void extract_lut_f(uint wa,uint wb,uint s,uint r,thread float v[8],const device float* lut) {
 #pragma unroll
 for(uint i=0u;i<8u;i++) v[i]=lut[state32(wa,wb,s,r,i)];
}
inline void extract_lut_h(uint wa,uint wb,uint s,uint r,thread float v[8],const device half* lut) {
 #pragma unroll
 for(uint i=0u;i<8u;i++) v[i]=float(lut[state32(wa,wb,s,r,i)]);
}
kernel void make_table(device float* lut [[buffer(0)]],device half* lutH [[buffer(1)]],uint gid [[thread_position_in_grid]]) {
 uint4 p=uint4(4u*gid,4u*gid+1u,4u*gid+2u,4u*gid+3u);
 p=0x3b603b60u ^ ((p*0xCBAC1FEDu)&0x8fff8fffu);
 half2 h0=as_type<half2>(p.x),h1=as_type<half2>(p.y),h2=as_type<half2>(p.z),h3=as_type<half2>(p.w);
 float4 vals=float4(float(h0.x+h0.y),float(h1.x+h1.y),float(h2.x+h2.y),float(h3.x+h3.y));
 for(uint i=0;i<4;i++){lut[4u*gid+i]=vals[i];lutH[4u*gid+i]=half(vals[i]);}
}
"""
func vectorLookupHelper(_ texture:Bool)->String {
 var s=originalHelper.replacingOccurrences(of:"extract_v_mcg_32(",with:texture ? "extract_lut_t(":"extract_lut_p(")
 s=s.replacingOccurrences(of:"thread float v[8])",with:texture ? "thread float v[8], texture2d<uint,access::read> lut)":"thread float v[8], const device uint* lut)")
 for c in ["c0","c1"] {
  let entries=["x","y","z","w"].map{lane in texture ? "lut.read(uint2(\(c).\(lane)&255u,\(c).\(lane)>>8)).x":"lut[\(c).\(lane)]"}.joined(separator:",")
  s=s.replacingOccurrences(of:"\(c) = 0x3b603b60u ^ ((\(c) * 0xCBAC1FEDu) & 0x8fff8fffu);",with:"\(c) = uint4(\(entries));")
 }
 return s
}
func candidate(_ name:String,_ helper:String,_ ty:String)->String {
 var s=baseline.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:name)
 s=s.replacingOccurrences(of:"    uint lid [[thread_position_in_threadgroup]],",with:"    const device \(ty)* lut [[buffer(6)]],\n    uint lid [[thread_position_in_threadgroup]],")
 s=s.replacingOccurrences(of:"extract_v_mcg_32\\(([^;]+)\\);",with:"\(helper)($1, lut);",options:.regularExpression)
 return s
}
let base=baseline.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:"probe_base")
let f=candidate("probe_float","extract_lut_f","float"), h=candidate("probe_half","extract_lut_h","half")
let packedCandidate=candidate("probe_packed","extract_lut_p","uint")
let textureCandidate=candidate("probe_texture","extract_lut_t","uint").replacingOccurrences(of:"const device uint* lut [[buffer(6)]]",with:"texture2d<uint,access::read> lut [[texture(0)]]")
let bad=h.replacingOccurrences(of:"probe_half",with:"probe_bad").replacingOccurrences(of:"extract_lut_h(w0_0_0, w0_0_1, sh0, rsh0, v, lut);",with:"extract_lut_h(w0_0_0, w0_0_1, sh0, rsh0, v, lut); v[0]+=1.0f;")
func permutations(_ a:[Int])->[[Int]] {if a.isEmpty{return [[]]};return a.flatMap{x in permutations(a.filter{$0 != x}).map{[x]+$0}}}
let permutations4=permutations([0,1,2,3])
func fixedOrder(_ body:String,_ perm:[Int],_ carry:Bool)->String {
 let regex=try! NSRegularExpression(pattern:"(acc[0-9_]+) \\+= (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]);")
 var s=body;let ns=body as NSString
 let matches=regex.matches(in:body,range:NSRange(location:0,length:ns.length));precondition(matches.count==12,"must cover all twelve MLP accumulator sites")
 for m in matches.reversed(){let acc=ns.substring(with:m.range(at:1));let terms=(0..<4).map{i in (ns.substring(with:m.range(at:2+2*i)),ns.substring(with:m.range(at:3+2*i)))};var expr=carry ? acc:"\(terms[perm[0]].0)*\(terms[perm[0]].1)";for i in (carry ? 0:1)..<4{let t=terms[perm[i]];expr="fma(\(t.0),\(t.1),\(expr))"};let replacement=carry ? "\(acc) = \(expr);":"\(acc) += \(expr);";s.replaceSubrange(Range(m.range,in:s)!,with:replacement)}
 return s
}
indirect enum SumTree {case leaf(Int);case pair(SumTree,SumTree)}
func trees(_ leaves:[Int])->[SumTree] {
 if leaves.count==1{return [.leaf(leaves[0])]}
 let full=(1<<leaves.count)-1
 var result=[SumTree]()
 for mask in 1..<full where (mask&1) != 0 {let left=leaves.enumerated().filter{(mask&(1<<$0.offset)) != 0}.map{$0.element},right=leaves.enumerated().filter{(mask&(1<<$0.offset)) == 0}.map{$0.element};for a in trees(left){for b in trees(right){result.append(.pair(a,b))}}}
 return result
}
func render(_ t:SumTree)->String {switch t{case .leaf(let i):return i==4 ? "CARRY":"P\(i)*V\(i)";case .pair(let a,let b):if case .leaf(let i)=a,i<4{return "fma(P\(i),V\(i),\(render(b)))"};if case .leaf(let i)=b,i<4{return "fma(P\(i),V\(i),\(render(a)))"};return "(\(render(a))+\(render(b)))"}}
func treeOrder(_ body:String,_ tree:SumTree)->String {
 let regex=try! NSRegularExpression(pattern:"(acc[0-9_]+) \\+= (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]) \\+ (p[0-9]+) \\* (v(?:_[0-9]+)?\\[[0-9]+\\]);")
 var s=body;let ns=body as NSString;let matches=regex.matches(in:body,range:NSRange(location:0,length:ns.length));precondition(matches.count==12)
 for m in matches.reversed(){let acc=ns.substring(with:m.range(at:1));var expr=render(tree).replacingOccurrences(of:"CARRY",with:acc);for i in 0..<4{expr=expr.replacingOccurrences(of:"P\(i)",with:ns.substring(with:m.range(at:2+2*i))).replacingOccurrences(of:"V\(i)",with:ns.substring(with:m.range(at:3+2*i)))};s.replaceSubrange(Range(m.range,in:s)!,with:"\(acc) = \(expr);")};return s
}
let treeList=trees([0,1,2,3,4]);precondition(treeList.count==105)
func arithmeticVariants()->[(String,String)] {
 let kinds=["limbs16","mul24","range16"]
 return kinds.flatMap{kind -> [(String,String)] in
  let helperName="extract_\(kind)"
  var helper=originalHelper.replacingOccurrences(of:"extract_v_mcg_32(",with:helperName+"(")
  for c in ["c0","c1"] {
   let line="\(c) = 0x3b603b60u ^ ((\(c) * 0xCBAC1FEDu) & 0x8fff8fffu);"
   var expr=""
   if kind=="limbs16" {expr="ushort4 s_\(c)=ushort4(\(c)); ushort4 lo_\(c)=s_\(c)*ushort(0x1FEDu); ushort4 hi_\(c)=mulhi(s_\(c),ushort4(0x1FEDu))+s_\(c)*ushort(0xCBACu); \(c)=uint4(lo_\(c))|(uint4(hi_\(c))<<16);"}
   else if kind=="mul24" {expr="\(c)=mad24(\(c),uint4(0xAC1FEDu),(\(c)*0xCBu)<<24);"}
   else {expr="ushort4 s_\(c)=ushort4(\(c)); \(c)=uint4(s_\(c))*0xCBAC1FEDu;"}
   helper=helper.replacingOccurrences(of:line,with:expr+"\n \(c)=0x3b603b60u ^ (\(c)&0x8fff8fffu);")
  }
  let name="probe_arith_\(kind)",body=baseline.replacingOccurrences(of:"linear_gemv_ishizuki_k3_fused2_2col",with:name).replacingOccurrences(of:"extract_v_mcg_32(",with:helperName+"(")
  let badName=name+"_bad",badBody=body.replacingOccurrences(of:name,with:badName).replacingOccurrences(of:"\(helperName)(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"\(helperName)(w0_0_0, w0_0_1, sh0, rsh0, v); v[0]+=1.0f;")
  return [(name,helper+body),(badName,badBody)]
 }
}
func pipelineVariants()->[(String,String)] {
 return [0,1,2,3,7,21].flatMap{unroll -> [(String,String)] in
  let name="probe_static_u\(unroll)"
  var b=base.replacingOccurrences(of:"probe_base",with:name).replacingOccurrences(of:"const uint K = shape[0];",with:"constexpr uint K = 5376u;").replacingOccurrences(of:"const uint N_a = shape[1];",with:"constexpr uint N_a = 21504u;").replacingOccurrences(of:"const uint N_b = shape[2];",with:"constexpr uint N_b = 21504u;")
  if unroll>0 {b=b.replacingOccurrences(of:"for (; tk < k_unroll_end; tk += step) {",with:"#pragma unroll \(unroll)\n        for (; tk < k_unroll_end; tk += step) {")}
  let badName=name+"_bad",badBody=b.replacingOccurrences(of:name,with:badName).replacingOccurrences(of:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);",with:"extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v); v[0]+=1.0f;")
  return [(name,b),(badName,badBody)]
 }
}
let orderedVariants:[(String,String)]=pipeline ? pipelineVariants():(arith ? arithmeticVariants():(freezeReduction ? [("probe_base_noreassoc_red",base.replacingOccurrences(of:"probe_base",with:"probe_base_noreassoc_red").replacingOccurrences(of:"if (lid < 32u) {",with:"if (lid < 32u) {\n#pragma clang fp reassociate(off)")),("probe_lut_noreassoc_red",f.replacingOccurrences(of:"probe_float",with:"probe_lut_noreassoc_red").replacingOccurrences(of:"if (lid < 32u) {",with:"if (lid < 32u) {\n#pragma clang fp reassociate(off)"))]:(searchTree ? treeList.enumerated().map{i,t in let name="probe_tree_\(i)";return(name,treeOrder(f.replacingOccurrences(of:"probe_float",with:name),t))}:(searchOrder ? [false,true].flatMap{carry in permutations4.map{perm in let name="probe_order_\(carry ? "carry":"outside")_\(perm.map{String($0)}.joined())";return (name,fixedOrder(f.replacingOccurrences(of:"probe_float",with:name),perm,carry))}}:[]))))
let msl="#include <metal_stdlib>\nusing namespace metal;\n"+originalHelper+stateHelpers+vectorLookupHelper(false)+vectorLookupHelper(true)+base+f+h+packedCandidate+textureCandidate+bad+orderedVariants.map{$0.1}.joined(separator:"\n")
try msl.write(toFile:"/tmp/kaplumba-big-gains-research/lut_probe.metal",atomically:true,encoding:.utf8)
guard let d=MTLCreateSystemDefaultDevice(),let q=d.makeCommandQueue() else {fatalError("Metal unavailable")}
let opts=MTLCompileOptions(); opts.fastMathEnabled=true
let library=try d.makeLibrary(source:msl,options:opts)
let ps=try (["make_table","probe_base","probe_float","probe_half","probe_packed","probe_texture","probe_bad"]+orderedVariants.map{$0.0}).map{try d.makeComputePipelineState(function:library.makeFunction(name:$0)!)}
if compileOnly {print("Compiled \(ps.count) pipelines; no command buffers submitted");exit(0)}
let lut=d.makeBuffer(length:65536*4,options:.storageModeShared)!,lutH=d.makeBuffer(length:65536*2,options:.storageModeShared)!
let packedLut=d.makeBuffer(length:65536*4,options:.storageModeShared)!
let packedPtr=packedLut.contents().bindMemory(to:UInt32.self,capacity:65536)
for i in 0..<65536 {packedPtr[i]=0x3b603b60 ^ ((UInt32(i) &* 0xCBAC1FED)&0x8fff8fff)}
let td=MTLTextureDescriptor.texture2DDescriptor(pixelFormat:.r32Uint,width:256,height:256,mipmapped:false);td.storageMode = .shared;td.usage = .shaderRead
let texture=d.makeTexture(descriptor:td)!;texture.replace(region:MTLRegionMake2D(0,0,256,256),mipmapLevel:0,withBytes:packedLut.contents(),bytesPerRow:256*4)
let cb=q.makeCommandBuffer()!,enc=cb.makeComputeCommandEncoder()!;enc.setComputePipelineState(ps[0]);enc.setBuffer(lut,offset:0,index:0);enc.setBuffer(lutH,offset:0,index:1);enc.dispatchThreads(MTLSize(width:16384,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1));enc.endEncoding();cb.commit();cb.waitUntilCompleted();guard cb.status == .completed else {fatalError("table generation failed")}
let lf=lut.contents().bindMemory(to:Float.self,capacity:65536),lh=lutH.contents().bindMemory(to:UInt16.self,capacity:65536)
var halfDiff=0;for i in 0..<65536 {if Float(Float16(bitPattern:lh[i])).bitPattern != lf[i].bitPattern {halfDiff+=1}}
print("DEVICE \(d.name) table_half_roundtrip_differences=\(halfDiff)/65536; exact production fused2_2col body")
func median(_ a:[Double])->Double {let s=a.sorted();return (s[(s.count-1)/2]+s[s.count/2])/2}
func test(_ K:Int,_ N:Int,_ stride:Int)throws {
 var seed:UInt64=0x123456789abcdef
 func rnd()->UInt32 {seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
 func packed()->MTLBuffer {let b=d.makeBuffer(length:K*N*3/8,options:.storageModeShared)!;let p=b.contents().bindMemory(to:UInt32.self,capacity:b.length/4);for i in 0..<b.length/4 {p[i]=rnd()};return b}
 let w=[packed(),packed()],x=d.makeBuffer(length:(K+stride)*2,options:.storageModeShared)!;let xp=x.contents().bindMemory(to:UInt16.self,capacity:K+stride);for i in 0..<K+stride{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let armCount=6+orderedVariants.count
 let outputs=(0..<armCount).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}}
 let shape:[UInt32]=[UInt32(K),UInt32(N),UInt32(N),UInt32(stride)]
 func run(_ arm:Int,_ reps:Int)->Double {
  let c=q.makeCommandBuffer()!,e=c.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm+1]);for i in 0..<2{e.setBuffer(w[i],offset:0,index:i);e.setBuffer(outputs[arm][i],offset:0,index:i+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};if arm==4{e.setTexture(texture,index:0)}else if arm>0{e.setBuffer(arm==1 || arm>=6 ? lut:(arm==2 || arm==5 ? lutH:packedLut),offset:0,index:6)}
  for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/32,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();c.commit();c.waitUntilCompleted();guard c.status == .completed else{fatalError("GPU failure \(String(describing:c.error))")};return (c.gpuEndTime-c.gpuStartTime)*1000/Double(reps)
 }
 for a in 0..<armCount{_=run(a,1)};var diffs=Array(repeating:0,count:armCount-1);for col in 0..<2{let a=outputs[0][col].contents().bindMemory(to:UInt32.self,capacity:N);for arm in 1..<armCount{let b=outputs[arm][col].contents().bindMemory(to:UInt32.self,capacity:N);for i in 0..<N{if a[i] != b[i]{diffs[arm-1]+=1}}}}
 print("CHECK K=\(K) N=\(N) stride=\(stride) raw_words=\(2*N) float_diffs=\(diffs[0]) half_diffs=\(diffs[1]) packed_diffs=\(diffs[2]) texture_diffs=\(diffs[3]) sabotage_diffs=\(diffs[4])")
 for arm in 1..<5 {var maxAbs:Float=0,maxUlp:UInt32=0,halfDiff=0;for col in 0..<2{let a=outputs[0][col].contents().bindMemory(to:Float.self,capacity:N),b=outputs[arm][col].contents().bindMemory(to:Float.self,capacity:N);for i in 0..<N{maxAbs=max(maxAbs,abs(a[i]-b[i]));let ai=a[i].bitPattern,bi=b[i].bitPattern;let ao=(ai&0x80000000)==0 ? (ai|0x80000000):~ai,bo=(bi&0x80000000)==0 ? (bi|0x80000000):~bi;maxUlp=max(maxUlp,ao>bo ? ao-bo:bo-ao);if Float16(a[i]).bitPattern != Float16(b[i]).bitPattern{halfDiff+=1}}};print("ERROR arm=\(arm) max_abs=\(maxAbs) max_ulp=\(maxUlp) fp16_diffs=\(halfDiff)")}
 var badVsClean=0;for col in 0..<2{let a=outputs[2][col].contents().bindMemory(to:UInt32.self,capacity:N),b=outputs[5][col].contents().bindMemory(to:UInt32.self,capacity:N);for i in 0..<N{if a[i] != b[i]{badVsClean+=1}}}
 print("LUT_RED_CONTROL mutated_vs_clean_half=\(badVsClean)")
 guard badVsClean>0 else {fatalError("sabotage not detected against clean candidate")}
 for i in 0..<orderedVariants.count{print("ORDER \(orderedVariants[i].0) raw_differences=\(diffs[5+i])")}
 let timingArms=(arith || pipeline) ? Array(Swift.stride(from:6,to:armCount,by:2)):Array(1..<5)
 for arm in timingArms where diffs[arm-1]==0 || timingRejected {
  if arith || pipeline {precondition(diffs[arm]>0,"candidate sabotage not detected")}
  if diffs[arm-1] != 0 {print("INVALID_TIMING arm=\(arm): raw equality failed; diagnostic only; cannot retain")}
  for _ in 0..<64{_=run(0,4);_=run(arm,4)}
  var aTimes=[Double](),bTimes=[Double](),gains=[Double](),aa=[Double]()
  for _ in 0..<16{let a=run(0,4),b=run(arm,4),c=run(arm,4),z=run(0,4);aTimes.append((a+z)/2);bTimes.append((b+c)/2);gains.append(100*((a+z)/(b+c)-1))}
  for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))}
  print(String(format:"TIMING arm=%d A=%.6fms B=%.6fms gain=%.3f%% range=[%.3f,%.3f] wins=%d/16 AA=%.3f%% [%.3f,%.3f]",arm,median(aTimes),median(bTimes),median(gains),gains.min()!,gains.max()!,gains.filter{$0>0}.count,median(aa),aa.min()!,aa.max()!))
  print("GAINS arm=\(arm) \(gains.map{String(format:"%.3f",$0)}.joined(separator:","))")
 }
}
try test(5376,21504,0)
try test(5376,21504,5376)
if !pipeline {try test(592,256,592)}

```

## alignment_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],kapHome=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(kapHome+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{print("GPU busy");exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let helper=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path"),kernel=slice(src,"kernel void linear_gemv_ishizuki_k3_fused2_2col(","kernel void linear_gemv_ishizuki_k3_fused2_4col(")
guard let d=MTLCreateSystemDefaultDevice(),let q=d.makeCommandQueue() else{fatalError("Metal unavailable")}
let opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:"#include <metal_stdlib>\nusing namespace metal;\n"+helper+kernel,options:opts)
let ps=try d.makeComputePipelineState(function:lib.makeFunction(name:"linear_gemv_ishizuki_k3_fused2_2col")!)
let K=5376,N=21504,bytes=K*N*3/8,shape:[UInt32]=[5376,21504,21504,5376]
var seed:UInt64=0x123456789abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let base=(0..<2).map{_ in d.makeBuffer(length:bytes,options:.storageModeShared)!}
for w in base{let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=rnd()}}
let x=d.makeBuffer(length:K*4,options:.storageModeShared)!;let xp=x.contents().bindMemory(to:UInt16.self,capacity:K*2);for i in 0..<K*2{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
let out=(0..<3).map{_ in (0..<2).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!}}
func run(_ w:[MTLBuffer],_ offset:Int,_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps);for i in 0..<2{e.setBuffer(w[i],offset:offset,index:i);e.setBuffer(out[arm][i],offset:0,index:i+3)};e.setBuffer(x,offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:5)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/32,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();guard cb.status == .completed else{fatalError("GPU command failed \(String(describing:cb.error))")};return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
print("Same production shader and bytes, shifted tensor starts; K=5376 N=21504 stride_x=5376")
for pad in [4,16,28,64,128] {
 let shifted=(0..<2).map{_ in d.makeBuffer(length:bytes+pad+64,options:.storageModeShared)!}
 for i in 0..<2{memset(shifted[i].contents(),0,bytes+pad+64);memcpy(shifted[i].contents().advanced(by:pad),base[i].contents(),bytes)}
 _=run(base,0,0,1);_=run(shifted,pad,1,1);_=run(shifted,pad+4,2,1)
 var diff=0,bad=0;for col in 0..<2{let a=out[0][col].contents().bindMemory(to:UInt32.self,capacity:N),b=out[1][col].contents().bindMemory(to:UInt32.self,capacity:N),c=out[2][col].contents().bindMemory(to:UInt32.self,capacity:N);for i in 0..<N{if a[i] != b[i]{diff+=1};if a[i] != c[i]{bad+=1}}}
 print("ALIGN offset=\(pad) raw_differences=\(diff)/\(2*N), sabotage_differences=\(bad)");precondition(diff==0 && bad>0,"alignment identity/sabotage gate failed")
 for _ in 0..<64{_=run(base,0,0,4);_=run(shifted,pad,1,4)}
 var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]()
 for _ in 0..<16{let a=run(base,0,0,4),b=run(shifted,pad,1,4),c=run(shifted,pad,1,4),z=run(base,0,0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))}
 for _ in 0..<8{let a=run(base,0,0,4),b=run(base,0,0,4),c=run(base,0,0,4),z=run(base,0,0,4);aa.append(100*((a+z)/(b+c)-1))}
 print(String(format:"TIMING offset=%d aligned=%.6fms shifted=%.6fms aligned_to_shifted_gain=%.3f%% range=[%.3f,%.3f] AA=%.3f%% [%.3f,%.3f]",pad,median(at),median(bt),median(g),g.min()!,g.max()!,median(aa),aa.min()!,aa.max()!))
 print("GAINS \(g.map{String(format:"%.3f",$0)}.joined(separator:","))")
}

```

## contig_probe.swift

```swift
import Foundation
import Metal
import Darwin
setbuf(stdout,nil)
let root=CommandLine.arguments[1],home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_RDWR|O_CREAT,mode_t(0o600));guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)};defer{flock(fd,LOCK_UN);close(fd)}
func slice(_ s:String,_ a:String,_ b:String)->String{let x=s.range(of:a)!.lowerBound,y=s.range(of:b,range:x..<s.endIndex)!.lowerBound;return String(s[x..<y])}
let src=try String(contentsOfFile:root+"/crates/kernels/src/linear_repacked.metal",encoding:.utf8)
let old=slice(src,"static inline void extract_v_mcg_32(","// Scalar MCG path")
let body=slice(src,"kernel void linear_gemv_ishizuki_k3_colmajor_contig4(","kernel void linear_gemv_ishizuki_k3_colmajor_2col(")
let new="""
inline void quad_decode(uint H,thread float* v) {
 uint4 c=uint4(H>>16,(H>>13)&65535u,(H>>10)&65535u,(H>>7)&65535u);
 c=0x3b603b60u^((c*0xCBAC1FEDu)&0x8fff8fffu);
 half2 a=as_type<half2>(c.x),b=as_type<half2>(c.y),d=as_type<half2>(c.z),e=as_type<half2>(c.w);
 v[0]=float(a.x+a.y);v[1]=float(b.x+b.y);v[2]=float(d.x+d.y);v[3]=float(e.x+e.y);
}
inline void extract_twoquad(uint a,uint b,uint s,uint r,thread float v[8]) {
 uint H=(a<<s)|(b>>r);quad_decode(H,v);
 uint t=s+12u;uint local=t&31u;uint aa=t<32u?a:b;uint bb=t<32u?b:0u;
 uint H2=(aa<<local)|((local==0u)?0u:(bb>>(32u-local)));quad_decode(H2,v+4);
}
"""
let name="linear_gemv_ishizuki_k3_colmajor_contig4"
let candidate=body.replacingOccurrences(of:name,with:"probe_quad").replacingOccurrences(of:"extract_v_mcg_32(",with:"extract_twoquad(")
let broken=candidate.replacingOccurrences(of:"probe_quad",with:"probe_bad").replacingOccurrences(of:"extract_twoquad(t0[j0], t0[j1], sh0, rsh0, v);",with:"extract_twoquad(t0[j0], t0[j1], sh0, rsh0, v); v[0]+=1.0f;")
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions();opts.fastMathEnabled=true
let lib=try d.makeLibrary(source:"#include <metal_stdlib>\nusing namespace metal;\n"+old+new+body+candidate+broken,options:opts)
let ps=try [name,"probe_quad","probe_bad"].map{try d.makeComputePipelineState(function:lib.makeFunction(name:$0)!)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
var seed:UInt64=0x13579abcdef;func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
for (K,N) in [(5376,21504),(21504,5376),(592,256)] {
 let bytes=K*N*3/8,w=d.makeBuffer(length:bytes,options:.storageModeShared)!,x=d.makeBuffer(length:K*2,options:.storageModeShared)!
 let wp=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{wp[i]=rnd()};let xp=x.contents().bindMemory(to:UInt16.self,capacity:K);for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
 let out=(0..<3).map{_ in d.makeBuffer(length:N*4,options:.storageModeShared)!};let shape:[UInt32]=[UInt32(K),UInt32(N)]
 func run(_ arm:Int,_ reps:Int)->Double{let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;e.setComputePipelineState(ps[arm]);e.setBuffer(w,offset:0,index:0);e.setBuffer(x,offset:0,index:1);e.setBuffer(out[arm],offset:0,index:2);shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:3)};for _ in 0..<reps{e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))};e.endEncoding();cb.commit();cb.waitUntilCompleted();precondition(cb.status == .completed);return(cb.gpuEndTime-cb.gpuStartTime)*1000/Double(reps)}
 for a in 0..<3{_=run(a,1)};let p=out.map{$0.contents().bindMemory(to:UInt32.self,capacity:N)};var diff=0,bad=0;for i in 0..<N{if p[0][i] != p[1][i]{diff+=1};if p[1][i] != p[2][i]{bad+=1}}
 print("CHECK K=\(K) N=\(N) raw_diffs=\(diff)/\(N) mutation_diffs=\(bad)");guard diff==0 && bad>0 else{print("REJECT GPU identity gate; no timing for this fixture");continue}
 for _ in 0..<64{_=run(0,4);_=run(1,4)}
 var at=[Double](),bt=[Double](),g=[Double](),aa=[Double]()
 for _ in 0..<16{let a=run(0,4),b=run(1,4),c=run(1,4),z=run(0,4);at.append((a+z)/2);bt.append((b+c)/2);g.append(100*((a+z)/(b+c)-1))}
 for _ in 0..<8{let a=run(0,4),b=run(0,4),c=run(0,4),z=run(0,4);aa.append(100*((a+z)/(b+c)-1))}
 print(String(format:"TIMING K=%d N=%d baseline=%.6fms twoquad=%.6fms paired_gain=%.3f%% range=[%.3f,%.3f] AA=%.3f%% [%.3f,%.3f]",K,N,median(at),median(bt),median(g),g.min()!,g.max()!,median(aa),aa.min()!,aa.max()!));print("GAINS \(g)")
}

```
