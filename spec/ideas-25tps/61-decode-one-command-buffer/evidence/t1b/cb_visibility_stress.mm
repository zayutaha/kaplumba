#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static constexpr uint32_t kSegments = 48;
static constexpr uint32_t kCycles = 2084;
static constexpr uint64_t kBoundaries = uint64_t(kSegments) * kCycles;
static constexpr uint32_t kSourceWords = 4, kGridWords = 3, kKVWords = 8, kEmbeddingBytes = 32;
static const char *metalHelpers();

static void require(bool ok, NSString *message) {
  if (!ok) { std::fprintf(stderr, "ERROR: %s\n", message.UTF8String); std::exit(2); }
}
static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(std::floor(p * (v.size() - 1)))];
}
static id<MTLComputePipelineState> makePipeline(id<MTLDevice> device, NSString *name, NSString *body) {
  NSString *source = [NSString stringWithFormat:
    @"#include <metal_stdlib>\nusing namespace metal;\n%@\n"
     "kernel void %@ (device uint* slots [[buffer(0)]], device uint* sources [[buffer(1)]], "
     "device uint* grid [[buffer(2)]], device uint* kv [[buffer(3)]], device uchar* emb [[buffer(4)]], "
     "device uint* out [[buffer(5)]], uint gid [[thread_position_in_grid]]) { if(gid==0) { %@ } }",
     [NSString stringWithUTF8String:metalHelpers()], name, body];
  NSError *error = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
  require(lib != nil, [NSString stringWithFormat:@"Metal compile %@: %@", name, error]);
  id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
  require(p != nil, [NSString stringWithFormat:@"pipeline %@: %@", name, error]);
  return p;
}
static const char *kMetalFunctions =
  "uint hstep(uint h,uint x){ return (h ^ x) * 16777619u; }\n"
  "uint hword(uint h,uint x){h=hstep(h,x&255u);h=hstep(h,(x>>8)&255u);h=hstep(h,(x>>16)&255u);return hstep(h,(x>>24)&255u);}\n"
  "uint hash_slots(device uint* p){return hword(2166136261u,p[0]);}\n"
  "uint hash_sources(device uint* p){uint h=2166136261u; for(uint i=0;i<4;i++)h=hword(h,p[i]);return h;}\n"
  "uint hash_grid(device uint* p){uint h=2166136261u; for(uint i=0;i<3;i++)h=hword(h,p[i]);return h;}\n"
  "uint hash_kv(device uint* p){uint h=2166136261u; for(uint i=0;i<8;i++)h=hword(h,p[i]);return h;}\n"
  "uint hash_emb(device uchar* p){uint h=2166136261u; for(uint i=0;i<32;i++)h=hstep(h,uint(p[i]));return h;}\n";
static const char *metalHelpers() { return kMetalFunctions; }
struct Payload {
  uint32_t slot;
  uint32_t sources[kSourceWords];
  uint32_t grid[kGridWords];
  uint32_t kv[kKVWords];
  uint8_t emb[kEmbeddingBytes];
  uint32_t expected[5];
};
struct Buffers {
  id<MTLBuffer> slots, sources, grid, kv, emb, output, touch;
};
struct Report { uint64_t boundaries=0, stale=0; std::vector<double> idle; double busy=0; uint64_t checksum=0; };
static uint32_t hashCPU(const uint8_t *p, size_t n) {
  uint32_t h=2166136261u;
  for(size_t i=0;i<n;i++) h=(h ^ p[i])*16777619u;
  return h;
}
static Payload payloadFor(uint32_t seed, uint64_t boundary) {
  Payload d{};
  uint32_t x=seed ^ uint32_t(boundary) ^ uint32_t(boundary >> 32) * 0x9e3779b9u;
  auto next=[&]() { x ^= x<<13; x ^= x>>17; x ^= x<<5; return x; };
  d.slot=next();
  for(auto &v:d.sources) v=next();
  for(auto &v:d.grid) v=next();
  for(auto &v:d.kv) v=next();
  for(auto &v:d.emb) v=uint8_t(next());
  d.expected[0]=hashCPU(reinterpret_cast<const uint8_t*>(&d.slot),sizeof(d.slot));
  d.expected[1]=hashCPU(reinterpret_cast<const uint8_t*>(d.sources),sizeof(d.sources));
  d.expected[2]=hashCPU(reinterpret_cast<const uint8_t*>(d.grid),sizeof(d.grid));
  d.expected[3]=hashCPU(reinterpret_cast<const uint8_t*>(d.kv),sizeof(d.kv));
  d.expected[4]=hashCPU(d.emb,sizeof(d.emb));
  return d;
}
static void writePayload(const Buffers &b, const Payload &d) {
  *static_cast<uint32_t*>(b.slots.contents)=d.slot;
  std::memcpy(b.sources.contents,d.sources,sizeof(d.sources));
  std::memcpy(b.grid.contents,d.grid,sizeof(d.grid));
  std::memcpy(b.kv.contents,d.kv,sizeof(d.kv));
  std::memcpy(b.emb.contents,d.emb,sizeof(d.emb));
}
static void bind(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, const Buffers &b, uint32_t outOffset,
                 id<MTLBuffer> output=nil) {
  [e setComputePipelineState:p];
  [e setBuffer:b.slots offset:0 atIndex:0]; [e setBuffer:b.sources offset:0 atIndex:1];
  [e setBuffer:b.grid offset:0 atIndex:2]; [e setBuffer:b.kv offset:0 atIndex:3];
  [e setBuffer:b.emb offset:0 atIndex:4]; [e setBuffer:(output ?: b.output) offset:outOffset atIndex:5];
  [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
}
static Buffers makeBuffers(id<MTLDevice> d) {
  Buffers b;
  auto shared=MTLResourceStorageModeShared;
  b.slots=[d newBufferWithLength:sizeof(uint32_t) options:shared];
  b.sources=[d newBufferWithLength:kSourceWords*sizeof(uint32_t) options:shared];
  b.grid=[d newBufferWithLength:kGridWords*sizeof(uint32_t) options:shared];
  b.kv=[d newBufferWithLength:kKVWords*sizeof(uint32_t) options:shared];
  b.emb=[d newBufferWithLength:kEmbeddingBytes options:shared];
  b.output=[d newBufferWithLength:kSegments*5*sizeof(uint32_t) options:shared];
  b.touch=[d newBufferWithLength:kSegments*sizeof(uint32_t) options:shared];
  require(b.slots&&b.sources&&b.grid&&b.kv&&b.emb&&b.output&&b.touch,@"buffer allocation failed");
  return b;
}
enum class Flush { None, Barrier, EncoderSplit, FreshCB };
static const char *flushName(Flush f) {
  switch(f){case Flush::None:return "none";case Flush::Barrier:return "barrier_after_wait";case Flush::EncoderSplit:return "separate_encoder_per_segment";case Flush::FreshCB:return "fresh_command_buffer_per_segment_control";}
  return "unknown";
}
static void mismatch(Report &r, uint64_t boundary, const char *name, uint32_t expected, uint32_t got) {
  ++r.stale;
  if(r.stale<=5) std::printf("MISMATCH boundary=%llu buffer=%s expected=%u got=%u\n",(unsigned long long)boundary,name,expected,got);
}
static void checkOutput(Report &r, const Buffers &b, const Payload &expected, uint32_t seg, uint64_t boundary, bool sabotage) {
  static const char *names[]={"expert_slot_table","source_offsets","indirect_grid","kv_locations","staged_embedding_bytes"};
  const uint32_t *got=static_cast<const uint32_t*>(b.output.contents)+seg*5;
  for(uint32_t i=0;i<5;i++) {
    uint32_t want=expected.expected[i];
    if(got[i]!=want) mismatch(r,boundary,names[i],want,got[i]);
    r.checksum += got[i];
  }
}
static void encodeCheck(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> check, const Buffers &b, uint32_t seg, bool barrier) {
  id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
  require(e!=nil,@"compute encoder allocation failed");
  if(barrier) {
    if(@available(macOS 10.14, *)) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  bind(e,check,b,seg*5*sizeof(uint32_t)); [e endEncoding];
}
static Report runSingleCB(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pre,
                          id<MTLComputePipelineState> check, Flush flush, bool cached, uint32_t seed, bool sabotage,double busyUs) {
  Report r; MTLSharedEventListener *listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0)];
  std::vector<double> cycleSpans;
  for(uint32_t cycle=0;cycle<kCycles;cycle++) {
    Buffers b=makeBuffers(device); id<MTLSharedEvent> ready=[device newSharedEvent], gate=[device newSharedEvent];
    require(ready&&gate,@"shared event allocation failed");
    auto cb=[queue commandBuffer];
    for(uint32_t seg=0;seg<kSegments;seg++) {
      const uint64_t boundary=uint64_t(cycle)*kSegments+seg;
      Payload d=payloadFor(seed,boundary);
      if(cached) {
        id<MTLComputeCommandEncoder> pe=[cb computeCommandEncoder];
        bind(pe,pre,b,seg*sizeof(uint32_t),b.touch); [pe endEncoding];
      }
      [cb encodeSignalEvent:ready value:seg+1];
      [cb encodeWaitForEvent:gate value:seg+1];
      if(flush==Flush::Barrier) encodeCheck(cb,check,b,seg,true);
      else encodeCheck(cb,check,b,seg,false);
      [ready notifyListener:listener atValue:seg+1 block:^(id<MTLSharedEvent>,uint64_t value) {
        if(!(sabotage && cycle==0 && seg==0)) writePayload(b,d);
        [gate setSignaledValue:value];
      }];
    }
    [cb commit]; [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted,@"single command buffer failed");
    cycleSpans.push_back(std::max(0.0,(cb.GPUEndTime-cb.GPUStartTime)*1e6));
    for(uint32_t seg=0;seg<kSegments;seg++) {
      const uint64_t boundary=uint64_t(cycle)*kSegments+seg; Payload d=payloadFor(seed,boundary);
      checkOutput(r,b,d,seg,boundary,sabotage&&boundary==0);
    }
    r.boundaries+=kSegments;
  }
  r.busy=busyUs;
  for(double span:cycleSpans) r.idle.push_back(std::max(0.0,(span-kSegments*busyUs)/(kSegments-1)));
  return r;
}
static Report runFreshCBControl(id<MTLDevice> device,id<MTLCommandQueue> queue,id<MTLComputePipelineState> pre,
                                id<MTLComputePipelineState> check,bool cached,uint32_t seed,bool sabotage) {
  Report r; MTLSharedEventListener *listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0)];
  Buffers b=makeBuffers(device); double priorEnd=0;
  for(uint64_t boundary=0;boundary<kBoundaries;boundary++) {
    uint32_t seg=uint32_t(boundary%kSegments); Payload d=payloadFor(seed,boundary);
    id<MTLSharedEvent> ready=[device newSharedEvent],gate=[device newSharedEvent];
    auto cb=[queue commandBuffer];
    if(cached) { id<MTLComputeCommandEncoder> pe=[cb computeCommandEncoder]; bind(pe,pre,b,0,b.touch); [pe endEncoding]; }
    [cb encodeSignalEvent:ready value:1]; [cb encodeWaitForEvent:gate value:1];
    encodeCheck(cb,check,b,0,false);
    [ready notifyListener:listener atValue:1 block:^(id<MTLSharedEvent>,uint64_t value) {
      if(!(sabotage && boundary==0)) writePayload(b,d);
      [gate setSignaledValue:value];
    }];
    [cb commit]; [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted,@"fresh command buffer failed");
    if(boundary) r.idle.push_back(std::max(0.0,(cb.GPUStartTime-priorEnd)*1e6));
    r.busy += std::max(0.0,(cb.GPUEndTime-cb.GPUStartTime)*1e6);
    priorEnd=cb.GPUEndTime;
    Payload expected=payloadFor(seed,boundary); checkOutput(r,b,expected,0,boundary,sabotage&&boundary==0);
    r.boundaries++;
  }
  r.busy /= kBoundaries;
  return r;
}
static double measureDispatchBusy(id<MTLDevice> device,id<MTLCommandQueue> queue,id<MTLComputePipelineState> pre,
                                 id<MTLComputePipelineState> check,bool cached,uint32_t seed) {
  Buffers b=makeBuffers(device); Payload d=payloadFor(seed,0); writePayload(b,d);
  double total=0; const uint32_t samples=1000;
  for(uint32_t i=0;i<samples;i++) {
    auto cb=[queue commandBuffer];
    if(cached) { id<MTLComputeCommandEncoder> pe=[cb computeCommandEncoder]; bind(pe,pre,b,0,b.touch); [pe endEncoding]; }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; bind(e,check,b,0); [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted,@"busy calibration command buffer failed");
    total+=std::max(0.0,(cb.GPUEndTime-cb.GPUStartTime)*1e6);
  }
  return total/samples;
}
static void printReport(const char *name,const Report &r,bool proxy) {
  std::printf("%s boundaries=%llu stale_reads=%llu idle_kind=%s median_us=%.3f p10_us=%.3f p90_us=%.3f checksum=%llu\n",
    name,(unsigned long long)r.boundaries,(unsigned long long)r.stale,proxy?"DERIVED_AGGREGATE_PROXY":"MEASURED_INTER_COMMAND_BUFFER",
    percentile(r.idle,.5),percentile(r.idle,.1),percentile(r.idle,.9),(unsigned long long)r.checksum);
}
int main(int argc,const char **argv) {@autoreleasepool {
  const bool sabotage=argc>1 && std::string(argv[1])=="--sabotage-skip-write";
  id<MTLDevice> device=MTLCreateSystemDefaultDevice(); require(device!=nil,@"no Metal device");
  id<MTLCommandQueue> queue=[device newCommandQueue]; require(queue!=nil,@"no command queue");
  const uint32_t seedA=0x61b0a11u, seedB=0x61b0b22u;
  id<MTLComputePipelineState> pre=makePipeline(device,@"prefetch",@"out[0]=hash_slots(slots)^hash_sources(sources)^hash_grid(grid)^hash_kv(kv)^hash_emb(emb);");
  id<MTLComputePipelineState> check=makePipeline(device,@"check",@"out[0]=hash_slots(slots); out[1]=hash_sources(sources); out[2]=hash_grid(grid); out[3]=hash_kv(kv); out[4]=hash_emb(emb);");
  std::printf("device=%s boundaries_per_variant=%llu cycles=%u segments_per_cycle=%u seed_none=0x%08x seed_cached=0x%08x storage=shared didModifyRange_used=no (only applies to managed storage)\n",
    device.name.UTF8String,(unsigned long long)kBoundaries,kCycles,kSegments,seedA,seedB);
  if(sabotage) {
    Report s=runSingleCB(device,queue,pre,check,Flush::None,false,seedA,true,0);
    printReport("SABOTAGE_none_A_skip_first_cpu_write",s,true);
    std::printf("SABOTAGE message: skipped boundary 0 CPU write; expected checksum mismatch is counted below; sabotage was isolated in this run.\n");
    return s.stale?0:3;
  }
  Report controls[2];
  double busyUs[2];
  for(uint32_t cached=0;cached<2;cached++) {
    busyUs[cached]=measureDispatchBusy(device,queue,pre,check,cached,cached?seedB:seedA);
    controls[cached]=runFreshCBControl(device,queue,pre,check,cached, cached?seedB:seedA,false);
    char label[160]; std::snprintf(label,sizeof(label),"flush=fresh_command_buffer_per_segment_control early_read=%s",cached?"cached_lines":"A_no_early_read");
    printReport(label,controls[cached],false);
    std::printf("  dispatch_busy_us=%.3f (MEASURED separate no-wait calibration); idle timestamps directly measured between command buffers; didModifyRange unused\n",busyUs[cached]);
  }
  const Flush modes[]={Flush::None,Flush::Barrier,Flush::EncoderSplit};
  const char *modeNames[]={"none","barrier_after_wait","separate_encoder_per_segment","fresh_command_buffer_per_segment_control"};
  for(uint32_t m=0;m<3;m++) for(uint32_t cached=0;cached<2;cached++) {
    const uint32_t seed=cached?seedB:seedA;
    char label[160]; std::snprintf(label,sizeof(label),"flush=%s early_read=%s",modeNames[m],cached?"cached_lines":"A_no_early_read");
    Report r;
    r=runSingleCB(device,queue,pre,check,modes[m],cached,seed,false,busyUs[cached]);
    printReport(label,r,m!=3);
    std::printf("  per-boundary timestamp sampling unsupported on this device; idle is DERIVED aggregate proxy = (whole-CB GPU span - 48 * standalone dispatch busy) / 47; dispatch busy %.3f us (MEASURED)\n",r.busy);
  }
  return 0;
}}
