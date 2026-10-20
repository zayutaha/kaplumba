import Foundation
import Metal
import Darwin

setbuf(stdout,nil)
let repo=CommandLine.arguments.count>1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let mode=ProcessInfo.processInfo.environment["KAPLUMBA_PARTIAL_SABOTAGE"] ?? ""
let home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_CREAT|O_RDWR,0o600)
guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)}
defer{_ = flock(fd,LOCK_UN);close(fd)}
let owner="4bpw partial research (pid \(getpid()))\n"
owner.withCString{_ = ftruncate(fd,0);_ = pwrite(fd,$0,strlen($0),0)}
func require(_ yes:Bool,_ message:String){if !yes{FileHandle.standardError.write(Data(("FAIL "+message+"\n").utf8));exit(1)}}
func read(_ path:String)throws->String{try String(contentsOfFile:repo+"/"+path,encoding:.utf8)}
func extract(_ source:String,_ name:String)->String{
    let start=source.range(of:"kernel void "+name+"(")!.lowerBound,brace=source[start...].firstIndex(of:"{")!
    var depth=0,end=brace
    for i in source[brace...].indices{if source[i]=="{"{depth+=1};if source[i]=="}"{depth-=1;if depth==0{end=source.index(after:i);break}}}
    return String(source[start..<end])
}
func rename(_ s:String,_ old:String,_ new:String)->String{s.replacingOccurrences(of:"kernel void "+old+"(",with:"kernel void "+new+"(")}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
var seed:UInt64=0x7391cafef00d1234
func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let linear=try read("crates/kernels/src/linear.metal"),repacked=try read("crates/kernels/src/linear_repacked.metal"),crux=try read("crates/kernels/src/crux3_decode_algebra.metal")
let production=linear+"\n"+repacked+"\n"+crux
let baselineName="linear_gemv_ishizuki_k4_colmajor_w2_exact_bench",body=extract(repacked,"linear_gemv_ishizuki_k4_colmajor_w2_exact_bench")
func partition(_ parts:Int)->String{
    var s=rename(body,baselineName,"research_partial_\(parts)")
    s=s.replacingOccurrences(of:"uint sg [[simdgroup_index_in_threadgroup]]",with:"uint local_sg [[simdgroup_index_in_threadgroup]]")
    s=s.replacingOccurrences(of:"threadgroup float red[SG][16];",with:"const uint sg = local_sg + (tgid / tiles_n) * \(8/parts)u;")
    s=s.replacingOccurrences(of:"for (uint tn = tgid; tn < tiles_n; tn += ntg)",with:"for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / \(parts)u)")
    let tail=s.range(of:"        if (lane % 4u == 0u) {")!
    s=String(s[..<tail.lowerBound])+"""
        if (lane % 4u == 0u) {
            y[sg * N + tn * 16u + lane / 4u] = acc0;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
"""
    require(!s.contains("threadgroup_barrier") && !s.contains("red["),"partial rewrite left reduction/barrier")
    return s
}
let reducer="""
kernel void research_reduce_eight(const device float *p [[buffer(0)]], device float *y [[buffer(1)]], constant uint &N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<N) { float sum=0.0f; for(uint g=0u;g<8u;++g) sum += p[g*N+i]; y[i]=sum; }
}
kernel void research_reduce_eight_bad(const device float *p [[buffer(0)]], device float *y [[buffer(1)]], constant uint &N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<N) { float sum=0.0f; for(uint g=0u;g<8u;++g) { uint k=g==1u?7u:(g==7u?1u:g); sum += p[k*N+i]; } y[i]=sum; }
}
"""
let parts=[1,2,4,8]
let additions=parts.map{partition($0)}.joined(separator:"\n")+"\n"+rename(partition(2),"research_partial_2","research_partial_bad").replacingOccurrences(of:"= acc0;",with:"= acc0 + 1.0f;")+"\n"+reducer+"\n"+rename(body,baselineName,"research_clone")
if let path=ProcessInfo.processInfo.environment["KAPLUMBA_PARTIAL_SHADER"]{try additions.write(toFile:path,atomically:true,encoding:.utf8)}
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions()
let prodLib=try d.makeLibrary(source:production,options:opts),lib=try d.makeLibrary(source:production+"\n"+additions,options:opts)
func ps(_ name:String,_ from:MTLLibrary?=nil)throws->MTLComputePipelineState{try d.makeComputePipelineState(function:(from ?? lib).makeFunction(name:name)!)}
let base=try ps(baselineName,prodLib),clone=try ps("research_clone"),finalize=try ps("linear_finalize_simd",prodLib)
let partitionPS=try parts.map{try ps("research_partial_\($0)")},partialBad=try ps("research_partial_bad"),reduce=try ps("research_reduce_eight"),reduceBad=try ps("research_reduce_eight_bad")
func buf(_ n:Int)->MTLBuffer{d.makeBuffer(length:n,options:.storageModeShared)!}
func encode(_ e:MTLComputeCommandEncoder,_ p:MTLComputePipelineState,_ bs:[(MTLBuffer,Int)],_ shape:[UInt32],_ groups:Int,_ threads:Int=256){
    e.setComputePipelineState(p);for(i,b) in bs.enumerated(){e.setBuffer(b.0,offset:b.1,index:i)}
    shape.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:bs.count)}
    e.dispatchThreadgroups(MTLSize(width:groups,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:threads,height:1,depth:1))
}
func run(_ work:(MTLComputeCommandEncoder)->Void)->Double{
    let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;work(e);e.endEncoding();cb.commit();cb.waitUntilCompleted()
    require(cb.status == .completed,"GPU \(String(describing:cb.error))")
    let ms=(cb.gpuEndTime-cb.gpuStartTime)*1000;require(ms.isFinite && ms>0,"invalid timing");return ms
}
func diff(_ a:MTLBuffer,_ b:MTLBuffer,_ N:Int,_ width:Int=4)->Int{
    if width==4{let p=a.contents().bindMemory(to:UInt32.self,capacity:N),v=b.contents().bindMemory(to:UInt32.self,capacity:N);return(0..<N).reduce(0){$0+(p[$1]==v[$1] ? 0:1)}}
    let p=a.contents().bindMemory(to:UInt16.self,capacity:N),v=b.contents().bindMemory(to:UInt16.self,capacity:N);return(0..<N).reduce(0){$0+(p[$1]==v[$1] ? 0:1)}
}
func paired(_ label:String,_ a:()->Double,_ b:()->Double){
    for _ in 0..<16{_=a();_=b()};var aa=[Double](),av=[Double](),bv=[Double](),gains=[Double]()
    for _ in 0..<16{let a0=a(),b0=b(),b1=b(),a1=a();av.append((a0+a1)/2);bv.append((b0+b1)/2);gains.append(100*((a0+a1)/(b0+b1)-1))}
    for _ in 0..<8{let a0=a(),a1=a(),a2=a(),a3=a();aa.append(100*((a0+a3)/(a1+a2)-1))}
    print("TIMING \(label) A_ms=\(median(av)) B_ms=\(median(bv)) gain_pct=\(median(gains)) gain_range=\(gains.min()!)...\(gains.max()!) AA_pct=\(median(aa)) AA_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) A=\(av) B=\(bv) gains=\(gains) AA=\(aa)")
}
print("ENV device=\(d.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) math=default sabotage=\(mode)")
var qualified=[Bool](repeating:true,count:4)
for(K,N) in [(128,128),(256,256),(592,256),(1024,1024),(5376,2048),(5376,4096),(5376,8192),(5376,16384),(8192,5376),(16384,5376),(5376,21504),(21504,5376)]{
    let packed=buf(K*N/2+256),x=buf(K*2),signs=buf(N*2),ref=buf(N*4),referenceHalf=buf(N*2),cloned=buf(N*4)
    let wp=packed.contents().advanced(by:256).bindMemory(to:UInt32.self,capacity:K*N/8),xp=x.contents().bindMemory(to:UInt16.self,capacity:K),sp=signs.contents().bindMemory(to:UInt16.self,capacity:N)
    for i in 0..<K*N/8{wp[i]=rnd()};for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern};for i in 0..<N{sp[i]=Float16(i%3==0 ? 0.0021 : -0.0017).bitPattern}
    _=run{e in encode(e,base,[(packed,256),(x,0),(ref,0)],[UInt32(K),UInt32(N)],N/16);encode(e,clone,[(packed,256),(x,0),(cloned,0)],[UInt32(K),UInt32(N)],N/16);encode(e,finalize,[(ref,0),(signs,0),(referenceHalf,0)],[UInt32(N/128)],N/128,32)}
    require(diff(ref,cloned,N)==0,"baseline/probe clone")
    for(a,p) in parts.enumerated(){
        let partials=buf(N*8*4),out=buf(N*4),halfOut=buf(N*2)
        memset(partials.contents(),0xff,partials.length);memset(out.contents(),0xff,out.length)
        let first=(mode=="partial" && p==2) ? partialBad:partitionPS[a],second=mode=="reduce" ? reduceBad:reduce
        _=run{e in encode(e,first,[(packed,256),(x,0),(partials,0)],[UInt32(K),UInt32(N)],p*N/16,256/p);encode(e,second,[(partials,0),(out,0)],[UInt32(N)],(N+255)/256);encode(e,finalize,[(out,0),(signs,0),(halfOut,0)],[UInt32(N/128)],N/128,32)}
        let raw=diff(ref,out,N),half=diff(referenceHalf,halfOut,N,2)
        let pp=partials.contents().bindMemory(to:Float.self,capacity:N*8)
        require((0..<N*8).allSatisfy{pp[$0].isFinite},"partial store coverage P=\(p) K=\(K) N=\(N)")
        print("CHECK P=\(p) K=\(K) N=\(N) raw_differences=\(raw) fp16_differences=\(half)")
        if !mode.isEmpty && (mode=="reduce" || p==2){require(raw==0,"partition equality P=\(p) K=\(K) N=\(N) raw=\(raw)")}
        if raw != 0 || half != 0{qualified[a]=false}
    }
}
print("QUALIFIED parts=\(parts) flags=\(qualified)")
for(K,N) in [(5376,2048),(5376,4096),(8192,5376),(5376,21504),(21504,5376)]{
    if !qualified.contains(true){break}
    let bytes=K*N/2,slots=max(8,(384*1024*1024+bytes-1)/bytes),weights=(0..<slots).map{_ in buf(bytes)},x=buf(K*2),out=buf(N*4),partials=buf(N*8*4)
    for w in weights{let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=rnd()}}
    let xp=x.contents().bindMemory(to:UInt16.self,capacity:K);for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
    func baseline()->Double{run{e in for w in weights{encode(e,base,[(w,0),(x,0),(out,0)],[UInt32(K),UInt32(N)],N/16)}}/Double(slots)}
    print("ROTATING K=\(K) N=\(N) bytes=\(slots*bytes) partial_bytes=\(partials.length)")
    for(a,p) in parts.enumerated() where qualified[a]{
        func candidate()->Double{run{e in for w in weights{encode(e,partitionPS[a],[(w,0),(x,0),(partials,0)],[UInt32(K),UInt32(N)],p*N/16,256/p);encode(e,reduce,[(partials,0),(out,0)],[UInt32(N)],(N+255)/256)}}/Double(slots)}
        paired("P\(p)_K\(K)_N\(N)",baseline,candidate)
    }
}
print("DONE no_product_integration=true full_model_loaded=false")
