// macOS standalone probe. Only the old checkpoint's 5 MiB local plane is packed per page.
// clang++ -std=c++20 -O3 checkpoint_ram.cpp -lcompression -o checkpoint_ram
#include <compression.h>
#include <sys/types.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using Bytes=std::vector<uint8_t>;
using Clock=std::chrono::steady_clock;
constexpr size_t slab=64*1024;
constexpr size_t locals=5*1024*1024;
static void require(bool ok,const char *why){if(!ok){fprintf(stderr,"%s\n",why);exit(1);}}

static compression_algorithm algorithm=COMPRESSION_LZ4;
static bool splitExponent=false;
struct Stripe {
    Bytes bytes;
    bool raw;
    explicit Stripe(const uint8_t *input){
        Bytes high(slab/2);
        bytes.resize(slab);
        for(size_t i=0;i<slab/2;++i){uint8_t lo=input[2*i], hi=input[2*i+1];
            bytes[i]=splitExponent ? (lo&127)|(hi&128) : lo;
            high[i]=splitExponent ? uint8_t((hi<<1)|(lo>>7)) : hi;}
        size_t n=compression_encode_buffer(bytes.data()+slab/2,slab/2,high.data(),high.size(),nullptr,algorithm);
        raw=n==0; if(raw) memcpy(bytes.data(),input,slab);
        else bytes.resize(slab/2+n);
        bytes.shrink_to_fit();
    }
    void restore(uint8_t *out,Bytes &scratch) const{
        if(raw){memcpy(out,bytes.data(),slab);return;}
        size_t n=compression_decode_buffer(scratch.data(),slab/2,bytes.data()+slab/2,bytes.size()-slab/2,nullptr,algorithm);
        require(n==slab/2,"bad compressed stripe");
        for(size_t i=0;i<n;++i){uint8_t lo=bytes[i], hi=scratch[i];
            out[2*i]=splitExponent ? uint8_t((hi<<7)|(lo&127)) : lo;
            out[2*i+1]=splitExponent ? (lo&128)|(hi>>1) : hi;}
    }
};
int main(int argc,char **argv){
    require(argc==3 || argc==4,"pass kv.slots and a manifest of old-window slot offsets, optionally exp-lzfse");
    if(argc==4){require(!strcmp(argv[3],"exp-lzfse"),"unknown codec");algorithm=COMPRESSION_LZFSE;splitExponent=true;}
    int fd=open(argv[1],O_RDONLY);require(fd>=0,"open slot file failed");
    std::ifstream manifest(argv[2]); std::vector<uint64_t> offsets;
    uint64_t offset;while(manifest>>offset)offsets.push_back(offset);
    require(!offsets.empty() && offsets.size()%32==0,"expected complete disjoint 32-page windows");
    std::vector<Stripe> stripes;stripes.reserve(offsets.size()*locals/slab);
    Bytes input(locals),out(locals),scratch(slab/2);size_t stored=0;
    for(auto off:offsets){
        require(pread(fd,input.data(),locals,off+(1<<20))==locals,"short slot read");
        for(size_t i=0;i<locals;i+=slab){
            auto &s=stripes.emplace_back(input.data()+i);
            s.restore(out.data()+i,scratch);stored+=s.bytes.capacity()+sizeof(Stripe);
        }
        require(!memcmp(input.data(),out.data(),locals),"restoration mismatch");
    }
    close(fd);
    printf("raw=%zu stored_with_metadata=%zu scratch=%zu\n",offsets.size()*locals,stored,scratch.size());
    Bytes window(32*locals);
    for(size_t run=0;run<5;++run){
        for(size_t group=0; group<offsets.size()/32;++group){
            auto start=Clock::now();
            for(size_t pos=0;pos<window.size();pos+=slab)
                stripes[(group*window.size()+pos)/slab].restore(window.data()+pos,scratch);
            printf("restore_ms %zu %zu %.3f\n",run,group,std::chrono::duration<double,std::milli>(Clock::now()-start).count());
        }
    }
}
