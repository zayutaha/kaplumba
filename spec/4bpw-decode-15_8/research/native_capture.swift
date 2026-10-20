import Foundation
import Metal
import Darwin

// Canonical lock also surrounds gpudebug replay. That child does not acquire
// the engine lock; never use this wrapper to start an engine/model child.
setbuf(stdout,nil)
let home=ProcessInfo.processInfo.environment["KAPLUMBA_HOME"] ?? NSHomeDirectory()+"/.kaplumba"
let fd=open(home+"/gpu.lock",O_CREAT|O_RDWR,0o600)
guard fd>=0 && flock(fd,LOCK_EX|LOCK_NB)==0 else{exit(75)}
defer{_ = flock(fd,LOCK_UN);close(fd)}
let owner="4bpw native research (pid \(getpid()))\n"
owner.withCString{_ = ftruncate(fd,0);_ = pwrite(fd,$0,strlen($0),0)}
func require(_ yes:Bool,_ message:String){if !yes{FileHandle.standardError.write(Data(("FAIL "+message+"\n").utf8));exit(1)}}
if CommandLine.arguments.count>1 && CommandLine.arguments[1]=="--replay"{
    let p=Process();p.executableURL=URL(fileURLWithPath:"/usr/bin/gpudebug");p.arguments=Array(CommandLine.arguments.dropFirst(2));try p.run();p.waitUntilExit();exit(p.terminationStatus)
}
require(CommandLine.arguments.count==4,"usage native_capture REPO {gate,down,kv} OUTPUT.gputrace; or --replay gpudebug arguments")
let repo=CommandLine.arguments[1],role=CommandLine.arguments[2],output=CommandLine.arguments[3]
let shape:[String:(Int,Int)]=["gate":(5376,21504),"down":(21504,5376),"kv":(5376,4096)]
require(shape[role] != nil,"unknown role")
require(!FileManager.default.fileExists(atPath:output),"capture output exists; use a fresh path")
let(K,N)=shape[role]!,d=MTLCreateSystemDefaultDevice()!,q=d.makeCommandQueue()!
func read(_ file:String)throws->String{try String(contentsOfFile:repo+"/crates/kernels/src/"+file,encoding:.utf8)}
let source=try read("linear.metal")+"\n"+read("linear_repacked.metal")+"\n"+read("crux3_decode_algebra.metal")
let library=try d.makeLibrary(source:source,options:MTLCompileOptions()),name="linear_gemv_ishizuki_k4_colmajor_w2_exact_bench"
let pipeline=try d.makeComputePipelineState(function:library.makeFunction(name:name)!)
func buf(_ n:Int)->MTLBuffer{d.makeBuffer(length:n,options:.storageModeShared)!}
let packed=buf(K*N/2),input=buf(K*2),result=buf(N*4)
var seed:UInt64=0x7391cafef00d1234
func rnd()->UInt32{seed ^= seed<<13;seed ^= seed>>7;seed ^= seed<<17;return UInt32(truncatingIfNeeded:seed)}
let wp=packed.contents().bindMemory(to:UInt32.self,capacity:packed.length/4),xp=input.contents().bindMemory(to:UInt16.self,capacity:K)
for i in 0..<packed.length/4{wp[i]=rnd()};for i in 0..<K{xp[i]=Float16(Float(Int(rnd()%2001)-1000)/1024).bitPattern}
memset(result.contents(),0xff,result.length)
let manager=MTLCaptureManager.shared(),descriptor=MTLCaptureDescriptor()
descriptor.captureObject=q;descriptor.destination = .gpuTraceDocument;descriptor.outputURL=URL(fileURLWithPath:output)
require(manager.supportsDestination(.gpuTraceDocument),"programmatic GPU trace unsupported")
try manager.startCapture(with:descriptor)
let cb=q.makeCommandBuffer()!;cb.label="F3 \(role) K\(K) N\(N) unchanged K4";let e=cb.makeComputeCommandEncoder()!
e.label=cb.label;e.setComputePipelineState(pipeline);e.setBuffer(packed,offset:0,index:0);e.setBuffer(input,offset:0,index:1);e.setBuffer(result,offset:0,index:2)
let params=[UInt32(K),UInt32(N)];params.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:3)}
e.dispatchThreadgroups(MTLSize(width:N/16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
e.endEncoding();cb.commit();cb.waitUntilCompleted();manager.stopCapture()
require(cb.status == .completed,"captured GPU work failed: \(String(describing:cb.error))")
let rp=result.contents().bindMemory(to:Float.self,capacity:N)
require((0..<N).allSatisfy{rp[$0].isFinite},"nonfinite/unwritten output")
require((0..<N).contains{rp[$0] != 0},"degenerate zero output")
print("CAPTURE role=\(role) K=\(K) N=\(N) function=\(name) groups=\(N/16) threads=256 default_math=true packed_bytes=\(packed.length) output_finite=true checksum=\(rp[0].bitPattern),\(rp[N-1].bitPattern) path=\(output) diagnostic_gpu_ms=\((cb.gpuEndTime-cb.gpuStartTime)*1000)")
print("DONE model_loaded=false product_changed=false")
