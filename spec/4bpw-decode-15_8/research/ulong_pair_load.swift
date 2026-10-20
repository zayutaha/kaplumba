import Foundation
import Metal
import Darwin

setbuf(stdout,nil)
let repo=CommandLine.arguments.count>1 ? CommandLine.arguments[1]:FileManager.default.currentDirectoryPath
let mode=ProcessInfo.processInfo.environment["KAPLUMBA_WORD_SABOTAGE"] ?? ""
let home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_CREAT|O_RDWR,0o600)
guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)}
defer{_ = flock(fd,LOCK_UN);close(fd)}
let owner="4bpw word research (pid \(getpid()))\n"
owner.withCString{_ = ftruncate(fd,0);_ = pwrite(fd,$0,strlen($0),0)}
func require(_ yes:Bool,_ message:String){if !yes{FileHandle.standardError.write(Data(("FAIL "+message+"\n").utf8));exit(1)}}
func read(_ path:String)throws->String{try String(contentsOfFile:repo+"/"+path,encoding:.utf8)}
func extract(_ source:String,_ name:String)->String{
    let start=source.range(of:"kernel void "+name+"(")!.lowerBound,brace=source[start...].firstIndex(of:"{")!;var depth=0,end=brace
    for i in source[brace...].indices{if source[i]=="{"{depth+=1};if source[i]=="}"{depth-=1;if depth==0{end=source.index(after:i);break}}}
    return String(source[start..<end])
}
func rename(_ s:String,_ old:String,_ new:String)->String{s.replacingOccurrences(of:"kernel void "+old+"(",with:"kernel void "+new+"(")}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
var seed:UInt64=0x7391cafef00d1234
func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let linear=try read("crates/kernels/src/linear.metal"),repacked=try read("crates/kernels/src/linear_repacked.metal"),crux=try read("crates/kernels/src/crux3_decode_algebra.metal")
let production=linear+"\n"+repacked+"\n"+crux,name="linear_gemv_ishizuki_k4_colmajor_w2_exact_bench",body=extract(repacked,"linear_gemv_ishizuki_k4_colmajor_w2_exact_bench")
var helpers="""
static inline uint2 research_words_fixed(const device uint *tile, uint lane) {
    uint own = tile[lane];
    uint previous = simd_shuffle_up(own, 1u);
    if (lane == 0u) previous = tile[31u];
    return uint2(previous, own);
}
static inline uint2 research_words_indexed(const device uint *tile, uint lane) {
    uint own = tile[lane];
    uint previous = simd_shuffle(own, ushort((lane + 31u) & 31u));
    return uint2(previous, own);
}
static inline uint2 research_words_quad(const device uint *tile, uint lane) {
    uint own = tile[lane];
    uint previous = quad_shuffle(own, ushort((lane + 3u) & 3u));
    if ((lane & 3u) == 0u) previous = tile[(lane + 31u) & 31u];
    return uint2(previous, own);
}
static inline uint2 research_words_rotate(const device uint *tile, uint lane) {
    uint own = tile[lane];
    uint previous = simd_shuffle_rotate_up(own, 1u);
    return uint2(previous, own);
}
static inline uint2 research_words_ulongpair(const device uint *tile, uint lane) {
    if (lane == 0u) return uint2(tile[31u], tile[0u]);
    const device ulong *pair = (const device ulong *)(tile + lane - 1u);
    return as_type<uint2>(pair[0]);
}
"""
if mode=="wrap"{helpers=helpers.replacingOccurrences(of:"previous = tile[31u]",with:"previous = tile[30u]")}
if mode=="quad-boundary"{helpers=helpers.replacingOccurrences(of:"previous = tile[(lane + 31u) & 31u]",with:"previous = tile[(lane + 30u) & 31u]")}
if mode=="rotate-wrap"{helpers=helpers.replacingOccurrences(of:"simd_shuffle_rotate_up(own, 1u)",with:"simd_shuffle_rotate_up(own, 2u)")}
if mode=="half-order"{helpers=helpers.replacingOccurrences(of:"return as_type<uint2>(pair[0]);",with:"return as_type<uint2>(pair[0]).yx;")}
let variants=["ulongpair"]
func candidate(_ kind:String)->String{
    var s=rename(body,name,"research_sharing_"+kind)
    for i in 0..<4{s=s.replacingOccurrences(of:"const ulong w\(i)a = t\(i)[j0], w\(i)b = t\(i)[j1];",with:"const uint2 pair\(i) = research_words_\(kind)(t\(i), lane);\n            const ulong w\(i)a = pair\(i).x, w\(i)b = pair\(i).y;")}
    s=s.replacingOccurrences(of:"const ulong a0 = t0[j0], a1 = t0[j1];",with:"const uint2 pair0 = research_words_\(kind)(t0, lane);\n            const ulong a0 = pair0.x, a1 = pair0.y;")
    require(s.contains("pair3") && !s.contains("= t0[j0]"),"candidate loader replacement")
    if mode=="gemv-"+kind{s=s.replacingOccurrences(of:"v[i] = decode_state(s & 0xffffu, CB);",with:"v[i] = decode_state(s & 0xffffu, CB) + (i == 0u ? 1.0f : 0.0f);")}
    return s
}
let basis=variants.map{kind in """
kernel void research_basis_\(kind)(const device uint *input [[buffer(0)]], device uint2 *output [[buffer(1)]], constant uint &unused [[buffer(2)]], uint lane [[thread_index_in_simdgroup]], uint group [[threadgroup_position_in_grid]]) {
    output[group * 32u + lane] = research_words_\(kind)(input + group * 32u, lane);
}
"""}.joined(separator:"\n")
let additions=helpers+"\n"+variants.map{candidate($0)}.joined(separator:"\n")+"\n"+basis+"\n"+rename(body,name,"research_sharing_clone")
if let path=ProcessInfo.processInfo.environment["KAPLUMBA_WORD_SHADER"]{try additions.write(toFile:path,atomically:true,encoding:.utf8)}
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions()
let prodLib=try d.makeLibrary(source:production,options:opts),lib=try d.makeLibrary(source:production+"\n"+additions,options:opts)
func ps(_ s:String,_ from:MTLLibrary?=nil)throws->MTLComputePipelineState{try d.makeComputePipelineState(function:(from ?? lib).makeFunction(name:s)!)}
let base=try ps(name,prodLib),clone=try ps("research_sharing_clone"),finish=try ps("linear_finalize_simd",prodLib),transform=try ps("linear_input_transform",prodLib)
let candidates=try variants.map{try ps("research_sharing_"+$0)},basisPS=try variants.map{try ps("research_basis_"+$0)}
func buf(_ n:Int)->MTLBuffer{d.makeBuffer(length:n,options:.storageModeShared)!}
func encode(_ e:MTLComputeCommandEncoder,_ p:MTLComputePipelineState,_ bs:[(MTLBuffer,Int)],_ params:[UInt32],_ groups:Int,_ threads:Int=256){
    e.setComputePipelineState(p);for(i,b) in bs.enumerated(){e.setBuffer(b.0,offset:b.1,index:i)}
    params.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:bs.count)}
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
    for _ in 0..<8{_=a();_=b()};var aa=[Double](),av=[Double](),bv=[Double](),gains=[Double]()
    for _ in 0..<16{let a0=a(),b0=b(),b1=b(),a1=a();av.append((a0+a1)/2);bv.append((b0+b1)/2);gains.append(100*((a0+a1)/(b0+b1)-1))}
    for _ in 0..<8{let a0=a(),a1=a(),a2=a(),a3=a();aa.append(100*((a0+a3)/(a1+a2)-1))}
    print("TIMING \(label) A_ms=\(median(av)) B_ms=\(median(bv)) gain_pct=\(median(gains)) gain_range=\(gains.min()!)...\(gains.max()!) AA_pct=\(median(aa)) AA_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) A=\(av) B=\(bv) gains=\(gains) AA=\(aa)")
}
print("ENV device=\(d.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) default_math=true sabotage=\(mode)")
do{
    let input=buf(1024*32*4),out=buf(1024*32*8),ip=input.contents().bindMemory(to:UInt32.self,capacity:1024*32)
    memset(input.contents(),0,input.length);for bit in 0..<1024{ip[bit*32+bit/32]=1<<UInt32(bit%32)}
    for(a,kind) in variants.enumerated(){
        memset(out.contents(),0xff,out.length);_=run{e in encode(e,basisPS[a],[(input,0),(out,0)],[0],1024,32)}
        let op=out.contents().bindMemory(to:UInt32.self,capacity:1024*64)
        for bit in 0..<1024{for lane in 0..<32{
            let offset=(bit*32+lane)*2,expected=ip[bit*32+(lane+31)%32]
            require(op[offset]==expected && op[offset+1]==ip[bit*32+lane],"GPU word basis kind=\(kind) bit=\(bit) lane=\(lane) previous=\(op[offset]) expected=\(expected)")
        }}
        print("GPU_WORD_BASIS kind=\(kind) complete_word_pairs=32768 passed=true")
    }
}
var qualified=[Bool](repeating:true,count:variants.count)
for(K,N) in [(128,128),(256,256),(592,256),(1024,1024),(5376,2048),(5376,4096),(5376,8192),(5376,16384),(8192,5376),(16384,5376),(5376,21504),(21504,5376)]{
    let packed=buf(K*N/2+256),x=buf(K*2),signs=buf(N*2),ref=buf(N*4),refHalf=buf(N*2),copied=buf(N*4)
    let wp=packed.contents().advanced(by:256).bindMemory(to:UInt32.self,capacity:K*N/8),xp=x.contents().bindMemory(to:UInt16.self,capacity:K),sp=signs.contents().bindMemory(to:UInt16.self,capacity:N)
    for i in 0..<K*N/8{wp[i]=rnd()};for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern};for i in 0..<N{sp[i]=Float16(i%3==0 ? 0.0021:-0.0017).bitPattern}
    _=run{e in encode(e,base,[(packed,256),(x,0),(ref,0)],[UInt32(K),UInt32(N)],N/16);encode(e,clone,[(packed,256),(x,0),(copied,0)],[UInt32(K),UInt32(N)],N/16);encode(e,finish,[(ref,0),(signs,0),(refHalf,0)],[UInt32(N/128)],N/128,32)}
    require(diff(ref,copied,N)==0,"baseline/probe clone")
    for(a,kind) in variants.enumerated(){
        let out=buf(N*4),half=buf(N*2);memset(out.contents(),0xff,out.length)
        _=run{e in encode(e,candidates[a],[(packed,256),(x,0),(out,0)],[UInt32(K),UInt32(N)],N/16);encode(e,finish,[(out,0),(signs,0),(half,0)],[UInt32(N/128)],N/128,32)}
        let raw=diff(ref,out,N),h=diff(refHalf,half,N,2)
        print("CHECK kind=\(kind) K=\(K) N=\(N) raw=\(raw) half=\(h)")
        if mode=="gemv-"+kind{require(raw==0,"selected candidate GEMV kind=\(kind) K=\(K) N=\(N) raw=\(raw)")}
        if raw != 0 || h != 0{qualified[a]=false}
    }
}
print("QUALIFIED_SYNTHETIC variants=\(variants) flags=\(qualified)")
// Expand real tensors only after compiled numeric gates; never time rejected code.
if qualified.contains(true){
    let model=NSHomeDirectory()+"/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
    let index=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:model+"/model.safetensors.index.json"))) as! [String:Any],map=index["weight_map"] as! [String:String]
    func tensor(_ name:String)throws->MTLBuffer{
        let fh=try FileHandle(forReadingFrom:URL(fileURLWithPath:model+"/"+map[name]!));defer{try? fh.close()}
        let size=try fh.read(upToCount:8)!.withUnsafeBytes{Int(UInt64(littleEndian:$0.loadUnaligned(as:UInt64.self)))},header=try JSONSerialization.jsonObject(with:try fh.read(upToCount:size)!) as! [String:Any],meta=header[name] as! [String:Any],o=meta["data_offsets"] as! [NSNumber],length=o[1].intValue-o[0].intValue
        try fh.seek(toOffset:UInt64(8+size)+o[0].uint64Value);let bytes=try fh.read(upToCount:length)!;require(bytes.count==length,"real tensor truncated")
        return bytes.withUnsafeBytes{d.makeBuffer(bytes:$0.baseAddress!,length:length,options:.storageModeShared)!}
    }
    for (projection,K,N) in [("mlp.gate_proj",5376,21504),("mlp.down_proj",21504,5376),("self_attn.k_proj",5376,4096)]{
        let prefix="model.language_model.layers.0."+projection,packed=try tensor(prefix+".trellis"),si=try tensor(prefix+".suh"),so=try tensor(prefix+".svh"),input=buf(K*2),x=buf(K*2),ref=buf(N*4),refHalf=buf(N*2)
        let ip=input.contents().bindMemory(to:UInt16.self,capacity:K);for i in 0..<K{ip[i]=Float16(sin(Float(i)*0.017)).bitPattern}
        _=run{e in encode(e,transform,[(input,0),(si,0),(x,0)],[UInt32(K/128)],K/128,32);encode(e,base,[(packed,0),(x,0),(ref,0)],[UInt32(K),UInt32(N)],N/16);encode(e,finish,[(ref,0),(so,0),(refHalf,0)],[UInt32(N/128)],N/128,32)}
        for(a,kind) in variants.enumerated() where qualified[a]{
            let out=buf(N*4),half=buf(N*2);_=run{e in encode(e,candidates[a],[(packed,0),(x,0),(out,0)],[UInt32(K),UInt32(N)],N/16);encode(e,finish,[(out,0),(so,0),(half,0)],[UInt32(N/128)],N/128,32)}
            let raw=diff(ref,out,N),h=diff(refHalf,half,N,2);print("REAL_CHECK kind=\(kind) projection=\(projection) raw=\(raw) half=\(h)");if raw != 0 || h != 0{qualified[a]=false}
        }
    }
}
print("QUALIFIED_REAL variants=\(variants) flags=\(qualified)")
for(K,N) in [(5376,4096),(5376,21504),(21504,5376)]{
    if !qualified.contains(true){break}
    let bytes=K*N/2,slots=max(8,(384*1024*1024+bytes-1)/bytes),repetitions=8,weights=(0..<slots).map{_ in buf(bytes)},x=buf(K*2),out=buf(N*4)
    for w in weights{let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=rnd()}}
    let xp=x.contents().bindMemory(to:UInt16.self,capacity:K);for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
    func time(_ p:MTLComputePipelineState)->Double{run{e in for _ in 0..<repetitions{for w in weights{encode(e,p,[(w,0),(x,0),(out,0)],[UInt32(K),UInt32(N)],N/16)}}}/Double(slots*repetitions)}
    print("ROTATING K=\(K) N=\(N) bytes=\(slots*bytes) repetitions=\(repetitions)")
    for(a,kind) in variants.enumerated() where qualified[a]{paired("\(kind)_K\(K)_N\(N)",{time(base)},{time(candidates[a])})}
}
print("DONE model_loaded=false product_changed=false")
