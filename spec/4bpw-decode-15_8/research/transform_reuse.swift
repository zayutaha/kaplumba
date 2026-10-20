import Foundation
import Metal
import Darwin

// Research only: unchanged production PSOs, separate bounded buffers, no model.
setbuf(stdout,nil)
let repo=CommandLine.arguments.count>1 ? CommandLine.arguments[1] : FileManager.default.currentDirectoryPath
let mode=ProcessInfo.processInfo.environment["KAPLUMBA_TRANSFORM_SABOTAGE"] ?? ""
let quick=ProcessInfo.processInfo.environment["KAPLUMBA_TRANSFORM_QUICK"] == "1"
let longTiming=ProcessInfo.processInfo.environment["KAPLUMBA_TRANSFORM_LONG"] == "1"
let only64=ProcessInfo.processInfo.environment["KAPLUMBA_TRANSFORM_ONLY64"] == "1"
let home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_CREAT|O_RDWR,0o600)
guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)}
defer{_ = flock(fd,LOCK_UN);close(fd)}
let owner="4bpw transform research (pid \(getpid()))\n"
owner.withCString{_ = ftruncate(fd,0);_ = pwrite(fd,$0,strlen($0),0)}
func require(_ yes:Bool,_ message:String){if !yes{FileHandle.standardError.write(Data(("FAIL "+message+"\n").utf8));exit(1)}}
func read(_ path:String)throws->String{try String(contentsOfFile:repo+"/"+path,encoding:.utf8)}
func median(_ a:[Double])->Double{let s=a.sorted();return(s[(s.count-1)/2]+s[s.count/2])/2}
var seed:UInt64=0x7391cafef00d1234
func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let production=try read("crates/kernels/src/linear.metal")+"\n"+read("crates/kernels/src/linear_repacked.metal")+"\n"+read("crates/kernels/src/crux3_decode_algebra.metal")
let d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!,opts=MTLCompileOptions()
let lib=try d.makeLibrary(source:production,options:opts)
let elements=try d.makeLibrary(source:read("crates/kernels/src/elements.metal"),options:opts)
func ps(_ name:String,_ from:MTLLibrary?=nil)throws->MTLComputePipelineState{try d.makeComputePipelineState(function:(from ?? lib).makeFunction(name:name)!)}
let transform=try ps("linear_input_transform"),finalize=try ps("linear_finalize_simd"),multi=try ps("input_norm_and_qkv_multi_transform")
let gemv=try ps("linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"),gelu=try ps("gated_gelu",elements)
func buf(_ n:Int)->MTLBuffer{d.makeBuffer(length:n,options:.storageModeShared)!}
func encode(_ e:MTLComputeCommandEncoder,_ p:MTLComputePipelineState,_ bs:[(MTLBuffer,Int)],_ params:[UInt32],_ groups:Int,_ threads:Int){
    e.setComputePipelineState(p);for(i,b) in bs.enumerated(){e.setBuffer(b.0,offset:b.1,index:i)}
    params.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:bs.count)}
    e.dispatchThreadgroups(MTLSize(width:groups,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:threads,height:1,depth:1))
}
func utility(_ e:MTLComputeCommandEncoder,_ p:MTLComputePipelineState,_ input:MTLBuffer,_ signs:MTLBuffer,_ out:MTLBuffer,_ n:Int,_ threads:Int=32,_ offset:Int=0){
    var groups=(n/128*32+threads-1)/threads
    if threads==64 && n==5376 && ((mode=="missing" && p === transform) || (mode=="missing-finalize" && p === finalize)){groups=max(0,groups-1)}
    if groups>0{encode(e,p,[(input,0),(signs,0),(out,offset)],[UInt32(n/128)],groups,threads)}
}
func run(_ work:(MTLComputeCommandEncoder)->Void)->Double{
    let cb=q.makeCommandBuffer()!,e=cb.makeComputeCommandEncoder()!;work(e);e.endEncoding();cb.commit();cb.waitUntilCompleted()
    require(cb.status == .completed,"GPU \(String(describing:cb.error))")
    let ms=(cb.gpuEndTime-cb.gpuStartTime)*1000;require(ms.isFinite && ms>0,"invalid timing");return ms
}
func diff(_ a:MTLBuffer,_ b:MTLBuffer,_ n:Int,_ width:Int=2,_ ao:Int=0,_ bo:Int=0)->Int{
    if width==4{let p=a.contents().advanced(by:ao).bindMemory(to:UInt32.self,capacity:n),v=b.contents().advanced(by:bo).bindMemory(to:UInt32.self,capacity:n);return(0..<n).reduce(0){$0+(p[$1]==v[$1] ? 0:1)}}
    let p=a.contents().advanced(by:ao).bindMemory(to:UInt16.self,capacity:n),v=b.contents().advanced(by:bo).bindMemory(to:UInt16.self,capacity:n);return(0..<n).reduce(0){$0+(p[$1]==v[$1] ? 0:1)}
}
func paired(_ label:String,_ a:()->Double,_ b:()->Double){
    for _ in 0..<8{_=a();_=b()};var aa=[Double](),av=[Double](),bv=[Double](),gains=[Double](),saved=[Double]()
    for _ in 0..<16{let a0=a(),b0=b(),b1=b(),a1=a();av.append((a0+a1)/2);bv.append((b0+b1)/2);gains.append(100*((a0+a1)/(b0+b1)-1));saved.append((a0+a1-b0-b1)/2)}
    for _ in 0..<8{let a0=a(),a1=a(),a2=a(),a3=a();aa.append(100*((a0+a3)/(a1+a2)-1))}
    print("TIMING \(label) A_ms=\(median(av)) B_ms=\(median(bv)) saved_ms=\(median(saved)) gain_pct=\(median(gains)) gain_range=\(gains.min()!)...\(gains.max()!) AA_pct=\(median(aa)) AA_range=\(aa.min()!)...\(aa.max()!)")
    print("PAIRS \(label) A=\(av) B=\(bv) saved=\(saved) gains=\(gains) AA=\(aa)")
}
func fillHalf(_ b:MTLBuffer,_ n:Int,_ fixture:Int=0,_ scale:Float=1){
    let p=b.contents().bindMemory(to:UInt16.self,capacity:n)
    let edge:[UInt16]=[0,0x8000,1,0x8001,0x3bff,0x3c00,0x3c01,0xbbff,0xbc00,0xbc01,0x0400,0x03ff]
    for i in 0..<n{p[i]=fixture==1 ? Float16(Float(Float16(bitPattern:edge[i%edge.count]))*scale).bitPattern : fixture==2 ? (i%2==0 ? 0:0x8000):Float16(Float(Int(rnd()%2001)-1000)/1024*scale).bitPattern}
}
let model=ProcessInfo.processInfo.environment["KAPLUMBA_RESEARCH_MODEL"] ?? NSHomeDirectory()+"/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020"
let index=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:model+"/model.safetensors.index.json"))) as! [String:Any]
let weightMap=index["weight_map"] as! [String:String]
var headers=[String:[String:Any]](),headSizes=[String:Int]()
func tensor(_ name:String)throws->MTLBuffer{
    let file=weightMap[name]!,fh=try FileHandle(forReadingFrom:URL(fileURLWithPath:model+"/"+file));defer{try? fh.close()}
    if headers[file]==nil{let bytes=try fh.read(upToCount:8)!;let size=bytes.withUnsafeBytes{Int(UInt64(littleEndian:$0.loadUnaligned(as:UInt64.self)))};headSizes[file]=size;headers[file]=try JSONSerialization.jsonObject(with:try fh.read(upToCount:size)!) as? [String:Any]}
    let meta=headers[file]![name] as! [String:Any],offset=meta["data_offsets"] as! [NSNumber],length=offset[1].intValue-offset[0].intValue
    try fh.seek(toOffset:UInt64(8+headSizes[file]!)+offset[0].uint64Value);let bytes=try fh.read(upToCount:length)!
    require(bytes.count==length,"truncated tensor \(name)")
    return bytes.withUnsafeBytes{d.makeBuffer(bytes:$0.baseAddress!,length:length,options:.storageModeShared)!}
}
print("ENV device=\(d.name) os=\(ProcessInfo.processInfo.operatingSystemVersionString) default_math=true sabotage=\(mode)")
let geometries=[32,64,128,256,512,1024].filter{$0<=min(transform.maxTotalThreadsPerThreadgroup,finalize.maxTotalThreadsPerThreadgroup)}
print("GEOMETRIES \(geometries) simd=\(transform.threadExecutionWidth)/\(finalize.threadExecutionWidth)")
for n in [128,256,384,640,1024,5376,8192,16384,21504]{
    let input=buf(n*2),signs=buf(n*2),raw=buf(n*4),reference=buf(n*2+512),out=buf(n*2+512)
    for fixture in 0..<3{
        fillHalf(input,n,fixture);fillHalf(signs,n,0,0.125)
        let rp=raw.contents().bindMemory(to:Float.self,capacity:n);for i in 0..<n{rp[i]=Float(Float16(bitPattern:input.contents().bindMemory(to:UInt16.self,capacity:n)[i]))}
        for(p,label,source) in [(transform,"transform",input),(finalize,"finalize",raw)]{
            _=run{e in utility(e,p,source,signs,reference,n,32,256)}
            for g in geometries{
                memset(out.contents(),0xa5,out.length)
                _=run{e in utility(e,p,source,signs,out,n,g,256)}
                let different=diff(reference,out,n,2,256,256)
                let bytes=out.contents().bindMemory(to:UInt8.self,capacity:out.length)
                require((0..<256).allSatisfy{bytes[$0]==0xa5} && (n*2+256..<out.length).allSatisfy{bytes[$0]==0xa5},"\(label) canary n=\(n) g=\(g)")
                require(different==0,"\(label) complete writes/bits n=\(n) g=\(g) fixture=\(fixture) differences=\(different)")
            }
        }
    }
    print("GEOMETRY_CHECK n=\(n) fixtures=3 kernels=2 all_bits_and_canaries=true")
}
// Census actual complete vectors: do not assume an equal sign pattern means equal scaling.
var qkvRepeated=0,mlpRepeated=0,unequalQKV=0,unequalMLP=0
for layer in 0..<60{
    let prefix="model.language_model.layers.\(layer)."
    let qs=try tensor(prefix+"self_attn.q_proj.suh"),ks=try tensor(prefix+"self_attn.k_proj.suh"),gs=try tensor(prefix+"mlp.gate_proj.suh"),us=try tensor(prefix+"mlp.up_proj.suh")
    let hasV=weightMap[prefix+"self_attn.v_proj.suh"] != nil,vs=try hasV ? tensor(prefix+"self_attn.v_proj.suh"):qs
    let sameQ=diff(qs,ks,5376)==0 && (!hasV || diff(qs,vs,5376)==0),sameM=diff(gs,us,5376)==0
    if !sameQ{unequalQKV+=1;qkvRepeated += hasV ? 3:2};if !sameM{unequalMLP+=1;mlpRepeated+=2}
}
print("VECTOR_CENSUS unequal_QKV_layers=\(unequalQKV) repeated_QKV_transforms=\(qkvRepeated) unequal_MLP_layers=\(unequalMLP) repeated_MLP_transforms=\(mlpRepeated)")
var qkvQualified=true
for n in [128,256,384,640,1024,5376]{
    let input=buf(n*2),norm=buf(n*2),normed=buf(n*2),signs=(0..<3).map{_ in buf(n*2)},pre=buf(n*6),recomputed=buf(n*6)
    for fixture in 0..<3{fillHalf(input,n,fixture);fillHalf(norm,n,0,0.8);for s in signs{fillHalf(s,n,0,0.125)}
        for hasV in [0,1]{
            _=run{e in encode(e,multi,[(input,0),(norm,0),(signs[0],0),(signs[1],0),(signs[2],0),(normed,0),(pre,0)],[UInt32(n),UInt32(n/128),Float(0.000001).bitPattern,UInt32(hasV)],1,1024);for a in 0..<(hasV+2){utility(e,transform,normed,signs[a],recomputed,n,32,a*n*2)}}
            let counts=(0..<(hasV+2)).map{diff(pre,recomputed,n,2,$0*n*2,$0*n*2)}
            if counts.contains(where:{$0 != 0}){qkvQualified=false}
            print("QKV_CHECK n=\(n) fixture=\(fixture) hasV=\(hasV) bit_differences=\(counts)")
        }
    }
}
print("QKV_PRECOMPUTED_QUALIFIED \(qkvQualified)")

func qkvChain(_ e:MTLComputeCommandEncoder,_ weights:[MTLBuffer],_ widths:[Int],_ input:MTLBuffer,_ norm:MTLBuffer,_ signs:[MTLBuffer],_ outputSigns:[MTLBuffer],_ normed:MTLBuffer,_ transformed:MTLBuffer,_ raw:[MTLBuffer],_ output:[MTLBuffer],_ reuse:Bool,_ geometry:Int){
    let K=5376,count=weights.count
    encode(e,multi,[(input,0),(norm,0),(signs[0],0),(signs[1],0),(signs[count-1],0),(normed,0),(transformed,0)],[UInt32(K),UInt32(K/128),Float(0.000001).bitPattern,UInt32(count==3 ? 1:0)],1,1024)
    for a in 0..<count{
        if !reuse{utility(e,transform,normed,signs[a],transformed,K,geometry)}
        let offset=reuse && mode != "qkv-offset" ? a*K*2:0,N=widths[a]
        encode(e,gemv,[(weights[a],0),(transformed,offset),(raw[a],0)],[UInt32(K),UInt32(N)],N/16,256)
        utility(e,finalize,raw[a],outputSigns[a],output[a],N,geometry)
    }
}
for layer in [0,5]{
    let K=5376,prefix="model.language_model.layers.\(layer).self_attn.",hasV=weightMap[prefix+"v_proj.trellis"] != nil,names=hasV ? ["q_proj","k_proj","v_proj"]:["q_proj","k_proj"]
    let weights=try names.map{try tensor(prefix+$0+".trellis")},signs=try names.map{try tensor(prefix+$0+".suh")},outputSigns=try names.map{try tensor(prefix+$0+".svh")},widths=weights.map{$0.length*2/K}
    let input=buf(K*2),norm=buf(K*2),normed=buf(K*2),transformed=buf(K*6),raw=(0..<2).map{_ in widths.map{buf($0*4)}},output=(0..<2).map{_ in widths.map{buf($0*2)}}
    fillHalf(norm,K,0,0.8)
    for fixture in 0..<3{fillHalf(input,K,fixture)
        _=run{e in qkvChain(e,weights,widths,input,norm,signs,outputSigns,normed,transformed,raw[0],output[0],false,32)}
        for g in [32,64,128,256]{
            _=run{e in qkvChain(e,weights,widths,input,norm,signs,outputSigns,normed,transformed,raw[1],output[1],true,g)}
            let rd=widths.indices.map{diff(raw[0][$0],raw[1][$0],widths[$0],4)},hd=widths.indices.map{diff(output[0][$0],output[1][$0],widths[$0])}
            print("REAL_QKV_CHECK layer=\(layer) widths=\(widths) fixture=\(fixture) geometry=\(g) raw=\(rd) half=\(hd)")
            require(rd.allSatisfy{$0==0} && hd.allSatisfy{$0==0},"QKV reused offsets/stage bits layer=\(layer) fixture=\(fixture) g=\(g)")
        }
    }
}

func chain(_ e:MTLComputeCommandEncoder,_ weights:[MTLBuffer],_ input:MTLBuffer,_ signs:[MTLBuffer],_ outputSigns:[MTLBuffer],_ downSigns:MTLBuffer,_ transformed:MTLBuffer,_ raw:[MTLBuffer],_ half:[MTLBuffer],_ activated:MTLBuffer,_ downTransformed:MTLBuffer,_ downRaw:MTLBuffer,_ downOut:MTLBuffer,_ reuse:Bool,_ geometry:Int){
    let K=5376,N=21504
    for a in 0..<2{utility(e,transform,input,signs[a],transformed,K,geometry,a*K*2)}
    for a in 0..<2{
        if !reuse{utility(e,transform,input,signs[a],transformed,K,geometry)}
        let offset=reuse && a==1 && mode != "offset" ? K*2:0
        encode(e,gemv,[(weights[a],0),(transformed,offset),(raw[a],0)],[UInt32(K),UInt32(N)],N/16,256)
        utility(e,finalize,raw[a],outputSigns[a],half[a],N,geometry)
    }
    encode(e,gelu,[(half[0],0),(half[1],0),(activated,0)],[UInt32(N)],(N+63)/64,64)
    utility(e,transform,activated,downSigns,downTransformed,N,geometry)
    encode(e,gemv,[(weights[2],0),(downTransformed,0),(downRaw,0)],[UInt32(N),UInt32(K)],K/16,256)
    utility(e,finalize,downRaw,outputSigns[2],downOut,K,geometry)
}
do{
    let K=5376,N=21504,prefix="model.language_model.layers.0.mlp."
    let weights=try ["gate_proj","up_proj","down_proj"].map{try tensor(prefix+$0+".trellis")}
    let signs=try ["gate_proj","up_proj"].map{try tensor(prefix+$0+".suh")},outputSigns=try ["gate_proj","up_proj","down_proj"].map{try tensor(prefix+$0+".svh")},downSigns=try tensor(prefix+"down_proj.suh")
    let input=buf(K*2),transformed=buf(K*4),raw=(0..<2).map{_ in (0..<2).map{_ in buf(N*4)}},half=(0..<2).map{_ in (0..<2).map{_ in buf(N*2)}}
    let activated=(0..<2).map{_ in buf(N*2)},downTransformed=(0..<2).map{_ in buf(N*2)},downRaw=(0..<2).map{_ in buf(K*4)},downOut=(0..<2).map{_ in buf(K*2)}
    for fixture in 0..<3{fillHalf(input,K,fixture)
        _=run{e in chain(e,weights,input,signs,outputSigns,downSigns,transformed,raw[0],half[0],activated[0],downTransformed[0],downRaw[0],downOut[0],false,32)}
        for g in [32,64,128,256]{
            _=run{e in chain(e,weights,input,signs,outputSigns,downSigns,transformed,raw[1],half[1],activated[1],downTransformed[1],downRaw[1],downOut[1],true,g)}
            let rawDiff=(0..<2).map{diff(raw[0][$0],raw[1][$0],N,4)},halfDiff=(0..<2).map{diff(half[0][$0],half[1][$0],N)}
            let act=diff(activated[0],activated[1],N),dt=diff(downTransformed[0],downTransformed[1],N),dr=diff(downRaw[0],downRaw[1],K,4),out=diff(downOut[0],downOut[1],K)
            print("REAL_MLP_CHECK fixture=\(fixture) geometry=\(g) gate_up_raw=\(rawDiff) gate_up_half=\(halfDiff) activation=\(act) down_transform=\(dt) down_raw=\(dr) output=\(out)")
            require(rawDiff.allSatisfy{$0==0} && halfDiff.allSatisfy{$0==0} && act==0 && dt==0 && dr==0 && out==0,"MLP reuse/geometry stage equality fixture=\(fixture) g=\(g)")
        }
    }
}
if !quick{
    for n in (longTiming ? []:[5376,21504]){
        let input=buf(n*2),raw=buf(n*4),signs=buf(n*2),out=buf(n*2);fillHalf(input,n);fillHalf(signs,n,0,0.125)
        let rp=raw.contents().bindMemory(to:Float.self,capacity:n);for i in 0..<n{rp[i]=Float(Int(rnd()%2001)-1000)/1024}
        for(p,label,source) in [(transform,"transform",input),(finalize,"finalize",raw)]{
            func time(_ g:Int)->Double{run{e in for _ in 0..<256{utility(e,p,source,signs,out,n,g)}}/256}
            for g in [64,128,256,512,1024] where geometries.contains(g){paired("utility_\(label)_n\(n)_g\(g)",{time(32)},{time(g)})}
        }
    }
    do{
        let K=5376,N=21504,slots=3,bytes=K*N/2,weights=(0..<slots*3).map{_ in buf(bytes)}
        for w in weights{let p=w.contents().bindMemory(to:UInt32.self,capacity:bytes/4);for i in 0..<bytes/4{p[i]=rnd()}}
        let input=buf(K*2),signs=(0..<2).map{_ in buf(K*2)},outputSigns=[buf(N*2),buf(N*2),buf(K*2)],downSigns=buf(N*2)
        fillHalf(input,K);for s in signs{fillHalf(s,K,0,0.125)};for(a,s) in outputSigns.enumerated(){fillHalf(s,a==2 ? K:N,0,0.002)};fillHalf(downSigns,N,0,0.125)
        let transformed=buf(K*4),raw=(0..<2).map{_ in buf(N*4)},half=(0..<2).map{_ in buf(N*2)},activated=buf(N*2),downTransformed=buf(N*2),downRaw=buf(K*4),downOut=buf(K*2)
        let repetitions=longTiming ? 32:1
        func time(_ reuse:Bool,_ g:Int)->Double{run{e in for _ in 0..<repetitions{for s in 0..<slots{chain(e,Array(weights[s*3..<s*3+3]),input,signs,outputSigns,downSigns,transformed,raw,half,activated,downTransformed,downRaw,downOut,reuse,g)}}}/Double(slots*repetitions)}
        print("ROTATING_MLP packed_bytes=\(bytes*slots*3) repetitions=\(repetitions) baseline_dispatches=12 reuse_dispatches=10")
        paired("MLP_reuse_only",{time(false,32)},{time(true,32)})
        for g in (only64 ? [64]:[64,128,256]){paired("MLP_geometry_only_g\(g)",{time(false,32)},{time(false,g)});paired("MLP_reuse_geometry_g\(g)",{time(false,32)},{time(true,g)})}
        let p=downOut.contents().bindMemory(to:UInt16.self,capacity:K);print("CHECKSUM \(p[0]) \(p[K-1])")
    }
    if longTiming && qkvQualified{
        for widths in [[8192,4096,4096],[16384,2048]]{
            let K=5376,total=widths.reduce(0,+)*K/2,slots=max(8,(384*1024*1024+total-1)/total),repetitions=16
            let weights=(0..<slots).map{_ in widths.map{buf(K*$0/2)}}
            for row in weights{for w in row{let p=w.contents().bindMemory(to:UInt32.self,capacity:w.length/4);for i in 0..<w.length/4{p[i]=rnd()}}}
            let input=buf(K*2),norm=buf(K*2),normed=buf(K*2),transformed=buf(K*6),signs=widths.map{_ in buf(K*2)},outputSigns=widths.map{buf($0*2)},raw=widths.map{buf($0*4)},output=widths.map{buf($0*2)}
            fillHalf(input,K);fillHalf(norm,K,0,0.8);for s in signs{fillHalf(s,K,0,0.125)};for(a,s) in outputSigns.enumerated(){fillHalf(s,widths[a],0,0.002)}
            func time(_ reuse:Bool,_ g:Int)->Double{run{e in for _ in 0..<repetitions{for s in 0..<slots{qkvChain(e,weights[s],widths,input,norm,signs,outputSigns,normed,transformed,raw,output,reuse,g)}}}/Double(slots*repetitions)}
            print("ROTATING_QKV widths=\(widths) packed_bytes=\(slots*total) repetitions=\(repetitions) baseline_dispatches=\(1+widths.count*3) reuse_dispatches=\(1+widths.count*2)")
            paired("QKV_\(widths.count)_reuse_only",{time(false,32)},{time(true,32)})
            paired("QKV_\(widths.count)_reuse_geometry64",{time(false,32)},{time(true,64)})
        }
    }
}
print("DONE full_model_loaded=false no_product_integration=true")
