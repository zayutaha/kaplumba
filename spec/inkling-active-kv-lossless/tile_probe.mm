// Standalone Metal read-path experiment. Input is an array of little-endian BF16 words.
// Build: clang++ -O3 -std=c++20 -fobjc-arc tile_probe.mm -framework Metal -framework Foundation -o tile_probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static const char *source = R"metal(
#include <metal_stdlib>
using namespace metal;
struct Tile { uint offset; uchar base, width; ushort reserved; };
inline ushort unpack(device const uchar *data, Tile t, uint i) {
    device const uchar *p = data + t.offset;
    if (t.width == 8) return ((device const ushort *)p)[i];
#ifdef FIXED4
    if (t.width == 4) {
        uint nibble = (uint(p[128 + i/2]) >> (4*(i&1))) & 15;
        uint sm=p[i];
        return ushort(((sm & 128u) << 8) | ((uint(t.base)+nibble) << 7) | (sm & 127u));
    }
#endif
    uint bit = i * t.width;
    uint off = 128 + bit / 8;
    uint word = uint(p[off]) | (uint(p[off+1]) << 8);
    uint exponent = uint(t.base) + ((word >> (bit % 8)) & ((1u << t.width)-1));
    uint sm = p[i];
    return ushort(((sm & 128u) << 8) | (exponent << 7) | (sm & 127u));
}
kernel void check(device const uchar *data [[buffer(0)]], device const Tile *tiles [[buffer(1)]],
                  device const ushort *raw [[buffer(2)]], device atomic_uint *errors [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (unpack(data, tiles[i/128], i%128) != raw[i])
        atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
}
// Both kernels do the same one-query dot product and reduction per 128-word tile.
kernel void plainDot(device const ushort *raw [[buffer(0)]], device const float *q [[buffer(2)]],
                     device float *out [[buffer(3)]], uint tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    float sum=0;
    for(uint i=lane; i<128; i+=32) sum=fma(as_type<float>(uint(raw[tile*128+i])<<16),q[i],sum);
    float total=simd_sum(sum); if(lane==0) out[tile]=total;
}
kernel void packedDot(device const uchar *data [[buffer(0)]], device const Tile *tiles [[buffer(1)]],
                      device const float *q [[buffer(2)]], device float *out [[buffer(3)]],
                      uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    Tile t=tiles[tile]; float sum=0;
    for(uint i=lane; i<128; i+=32) sum=fma(as_type<float>(uint(unpack(data,t,i))<<16),q[i],sum);
    float total=simd_sum(sum); if(lane==0) out[tile]=total;
}
)metal";
struct Tile { uint32_t offset; uint8_t base, width; uint16_t reserved; };
static_assert(sizeof(Tile)==8);
static void fail(const char *msg) { fprintf(stderr,"%s\n",msg); exit(1); }

int main(int argc, char **argv) { @autoreleasepool {
    if (argc!=2 && argc!=3) fail("pass a public BF16 page sample and optional fixed4");
    bool fixed = argc==3 && strcmp(argv[2],"fixed4")==0;
    if(argc==3 && !fixed) fail("unknown codec mode");
    std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
    auto bytes=file.tellg();
    if(bytes<=0 || bytes%256 || bytes>INT32_MAX) fail("invalid sample size");
    std::vector<uint16_t> raw(size_t(bytes)/2);
    file.seekg(0); if(!file.read((char*)raw.data(),bytes)) fail("sample read failed");
    std::vector<Tile> tiles; std::vector<uint8_t> packed;
    for(size_t start=0;start<raw.size();start+=128) {
        auto exponent=[&](int i){return uint32_t(raw[start+i]>>7)&255;};
        uint32_t lo=255,hi=0;
        for(int i=0;i<128;++i){lo=std::min(lo,exponent(i));hi=std::max(hi,exponent(i));}
        auto width=std::bit_width(hi-lo);
        if(fixed) width=width<=4?4:8;
        Tile t={uint32_t(packed.size()),uint8_t(lo),uint8_t(width),0};
        size_t length=width==8 ? 256 : 128+16*width+2;
        packed.resize(t.offset+((length+3)&~size_t(3)),0);
        uint8_t *p=packed.data()+t.offset;
        if(width==8) memcpy(p,raw.data()+start,256);
        else for(int i=0;i<128;++i){
            uint16_t v=raw[start+i]; p[i]=uint8_t(((v>>8)&128)|(v&127));
            uint32_t bit=i*width, code=(exponent(i)-lo)<<(bit%8);
            p[128+bit/8]|=code&255; p[129+bit/8]|=code>>8;
        }
        tiles.push_back(t);
    }
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); NSError *error=nil;
    NSString *kernel=[NSString stringWithUTF8String:source];
    if(fixed) kernel=[@"#define FIXED4 1\n" stringByAppendingString:kernel];
    id<MTLLibrary> lib=[dev newLibraryWithSource:kernel options:nil error:&error];
    if(!lib) fail(error.localizedDescription.UTF8String);
    auto pipeline=[&](NSString *name){NSError *e=nil; auto fn=[lib newFunctionWithName:name];
        auto state=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!state) fail(e.localizedDescription.UTF8String); return state;};
    auto plain=pipeline(@"plainDot"), compact=pipeline(@"packedDot"), check=pipeline(@"check");
    auto buffer=[&](const void *data,size_t size){id<MTLBuffer> b=[dev newBufferWithBytes:data length:size options:MTLResourceStorageModeShared]; if(!b) fail("buffer allocation failed"); return b;};
    float query[128]; for(int i=0;i<128;++i)query[i]=float((i*19)%43-21)/32;
    auto r=buffer(raw.data(),bytes), data=buffer(packed.data(),packed.size()), headers=buffer(tiles.data(),tiles.size()*sizeof(Tile)), q=buffer(query,sizeof(query));
    uint32_t zero=0; auto errors=buffer(&zero,4);
    auto out=[dev newBufferWithLength:tiles.size()*4 options:MTLResourceStorageModeShared];
    auto queue=[dev newCommandQueue];
    auto run=[&](id<MTLComputePipelineState> pipeline,bool verify,bool coded) {
        auto cmd=[queue commandBuffer]; auto e=[cmd computeCommandEncoder]; [e setComputePipelineState:pipeline];
        [e setBuffer:coded?data:r offset:0 atIndex:0]; [e setBuffer:headers offset:0 atIndex:1];
        [e setBuffer:verify?r:q offset:0 atIndex:2]; [e setBuffer:verify?errors:out offset:0 atIndex:3];
        NSUInteger threads=verify?128:32;
        [e dispatchThreadgroups:MTLSizeMake(tiles.size(),1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted]; if(cmd.error) fail(cmd.error.localizedDescription.UTF8String);
        return (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
    };
    run(check,true,true); if(*(uint32_t *)errors.contents) fail("GPU BF16 restoration mismatch");
    run(plain,false,false);
    std::vector<uint32_t> reference(tiles.size()); memcpy(reference.data(),out.contents,tiles.size()*4);
    run(compact,false,true); if(memcmp(reference.data(),out.contents,tiles.size()*4)) fail("dot products differ");
    printf("raw=%zu packed=%zu directory=%zu tiles=%zu\n",raw.size()*2,packed.size(),tiles.size()*sizeof(Tile),tiles.size());
    for(int i=0;i<9;++i){double a=run(plain,false,false),b=run(compact,false,true);printf("%.5f %.5f\n",a,b);}
    return 0;
}}
