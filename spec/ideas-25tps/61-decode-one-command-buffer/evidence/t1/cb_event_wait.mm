#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

static constexpr uint32_t kDispatches = 48;
static constexpr uint32_t kCycles = 200;
static constexpr uint64_t kExpectedPerCycle = uint64_t(kDispatches) * 7;

static void require(bool ok, NSString *message) {
  if (!ok) { std::fprintf(stderr, "ERROR: %s\n", message.UTF8String); std::exit(2); }
}
static double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(std::floor(p * (v.size() - 1)))];
}
static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, bool bad) {
  NSString *body = bad ? @"out[i] = 8u;" : @"out[i] = 7u;";
  NSString *src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void tiny(device uint* out [[buffer(0)]], constant uint& i [[buffer(1)]], uint gid [[thread_position_in_grid]]) { if (gid == 0) %@ }", body];
  NSError *error = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&error];
  require(lib != nil, [NSString stringWithFormat:@"Metal compile: %@", error]);
  id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny"] error:&error];
  require(p != nil, [NSString stringWithFormat:@"pipeline: %@", error]);
  return p;
}
static uint64_t checksum(id<MTLBuffer> output) {
  const uint32_t *p = static_cast<const uint32_t *>(output.contents);
  uint64_t sum = 0; for (uint32_t i = 0; i < kDispatches; ++i) sum += p[i]; return sum;
}
static void checkSum(id<MTLBuffer> output, bool bad) {
  const uint64_t wanted = bad ? kExpectedPerCycle + kDispatches : kExpectedPerCycle;
  const uint64_t got = checksum(output);
  if (got != kExpectedPerCycle) {
    std::printf("SABOTAGE checksum detected: expected %llu, got %llu\n", (unsigned long long)kExpectedPerCycle, (unsigned long long)got);
    require(bad, @"checksum mismatch in normal run");
  } else require(!bad, @"wrong-kernel sabotage unexpectedly passed checksum");
  (void)wanted;
}
static void dispatch(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> out, uint32_t i) {
  [e setComputePipelineState:p]; [e setBuffer:out offset:0 atIndex:0]; [e setBytes:&i length:sizeof(i) atIndex:1];
  [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
}
struct Stats { std::vector<double> values; std::vector<double> busy; uint64_t sum=0; };
static Stats runV1(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> p) {
  Stats s;
  for (uint32_t cycle=0; cycle<kCycles; ++cycle) {
    id<MTLBuffer> out=[device newBufferWithLength:kDispatches*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    double priorEnd=0;
    for (uint32_t i=0; i<kDispatches; ++i) {
      id<MTLCommandBuffer> cb=[queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      dispatch(e,p,out,i); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      require(cb.status==MTLCommandBufferStatusCompleted,@"V1 command did not complete");
      s.busy.push_back(std::max(0.0,(cb.GPUEndTime-cb.GPUStartTime)*1e6));
      if (i) s.values.push_back(std::max(0.0,(cb.GPUStartTime-priorEnd)*1e6));
      priorEnd=cb.GPUEndTime;
    }
    s.sum += checksum(out); require(checksum(out)==kExpectedPerCycle,@"V1 checksum failed");
  }
  return s;
}
static Stats runV2(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> p,
                   bool skipSignal, bool badKernel, double v1MeanBusyUs) {
  Stats s;
  for (uint32_t cycle=0; cycle<kCycles; ++cycle) {
    id<MTLBuffer> out=[device newBufferWithLength:kDispatches*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLSharedEvent> event=[device newSharedEvent]; event.signaledValue=1;
    MTLSharedEventListener *listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0)];
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    for (uint32_t i=0; i<kDispatches; ++i) {
      id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; dispatch(e,p,out,i); [e endEncoding];
      if (i+1<kDispatches) {
        [cb encodeSignalEvent:event value:i+2];
        const uint64_t next=i+3;
        [cb encodeWaitForEvent:event value:next];
        if (!(skipSignal && cycle==0 && i==10)) {
          [event notifyListener:listener atValue:i+2 block:^(id<MTLSharedEvent>, uint64_t value) {
            if (value+1 < next) return;
            [event setSignaledValue:next];
          }];
        }
      }
    }
    [cb commit];
    if (skipSignal && cycle==0) {
      const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(2);
      while (cb.status==MTLCommandBufferStatusScheduled && std::chrono::steady_clock::now()<until) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      if (cb.status!=MTLCommandBufferStatusCompleted) {
        std::printf("SABOTAGE skipped event signal: V2 command stalled at boundary 11 (status=%lu); releasing event for cleanup\n",(unsigned long)cb.status);
        [event setSignaledValue:kDispatches+2];
      } else require(false,@"skipped-signal sabotage did not stall");
    }
    [cb waitUntilCompleted]; require(cb.status==MTLCommandBufferStatusCompleted,@"V2 command did not complete after event release");
    const double spanUs=(cb.GPUEndTime-cb.GPUStartTime)*1e6;
    const double cycleIdle=std::max(0.0,spanUs-kDispatches*v1MeanBusyUs);
    for(uint32_t i=0;i+1<kDispatches;++i) s.values.push_back(cycleIdle/double(kDispatches-1));
    s.sum += checksum(out);
    if (cycle==0 && badKernel) checkSum(out,true);
    else require(checksum(out)==kExpectedPerCycle,@"V2 checksum failed");
  }
  return s;
}
static void report(const char *name, const Stats &s) {
  std::printf("%s boundaries=%zu median_us=%.3f p10_us=%.3f p90_us=%.3f checksum_total=%llu\n",name,s.values.size(),percentile(s.values,.5),percentile(s.values,.1),percentile(s.values,.9),(unsigned long long)s.sum);
}
int main(int argc, const char **argv) {
 @autoreleasepool {
  const bool sabotageWait=argc>1 && std::string(argv[1])=="--sabotage-wait";
  const bool sabotageChecksum=argc>1 && std::string(argv[1])=="--sabotage-checksum";
  id<MTLDevice> device=MTLCreateSystemDefaultDevice(); require(device!=nil,@"no Metal device");
  id<MTLCommandQueue> queue=[device newCommandQueue]; require(queue!=nil,@"no command queue");
  std::printf("device=%s dispatches=%u cycles=%u\n",device.name.UTF8String,kDispatches,kCycles);
  if (sabotageWait) { auto s=runV2(device,queue,pipeline(device,false),true,false,0); report("V2 sabotage",s); return 0; }
  if (sabotageChecksum) { (void)runV2(device,queue,pipeline(device,true),false,true,0); return 0; }
  Stats a=runV1(device,queue,pipeline(device,false)); report("V1",a);
  const double meanBusy=std::accumulate(a.busy.begin(),a.busy.end(),0.0)/a.busy.size();
  std::printf("V1 dispatch_busy_mean_us=%.3f (used to subtract busy work from V2 whole-buffer span)\n",meanBusy);
  Stats b=runV2(device,queue,pipeline(device,false),false,false,meanBusy); report("V2 aggregate-idle-proxy",b);
 }
 return 0;
}
