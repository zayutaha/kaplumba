// macOS arm64 read-path probe; immutable slots from a public diagnostic run.
// clang++ -std=c++20 -O3 -march=armv8-a+crc checkpoint_disk.cpp -o checkpoint_disk
#include <arm_acle.h>
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;
constexpr size_t globalSize = 1 << 20, localSize = 5 << 20;

static uint32_t update(uint32_t crc, const Bytes &bytes) {
    for (size_t i = 0; i < bytes.size(); i += 8) {
        uint64_t v;
        memcpy(&v, bytes.data() + i, 8);
        crc = __crc32cd(crc, v);
    }
    return crc;
}

static void readBytes(int fd, Bytes &buffer, uint64_t offset) {
    size_t done = 0;
    while (done < buffer.size()) {
        ssize_t n = pread(fd, buffer.data()+done, buffer.size()-done, offset+done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("incomplete slot read");
        done += n;
    }
}

struct Page {
    uint64_t offset;
    uint32_t checksum;
    Bytes global, local;
    void verify(const Bytes &localBytes) const {
        if (~update(update(~uint32_t{0}, global), localBytes) != checksum)
            throw std::runtime_error("full-slot checksum mismatch");
    }
};
using Window = std::vector<Page>;

static void restore(Window &window, int fd, const std::string &fault) {
    std::vector<Bytes> pending;
    for (auto &page : window) {
        auto &local = pending.emplace_back(localSize);
        bool last = pending.size() == window.size();
        readBytes(fd, local, last && fault=="short" ? (1ull<<50) : page.offset+globalSize);
        if (last && fault=="corrupt") local.back() ^= 1;
        page.verify(local);
    }
    // No restored data is published unless every page in this window validated.
    for (size_t i=0; i<window.size(); ++i) window[i].local.swap(pending[i]);
}

int main(int argc, char **argv) try {
    if (argc<4 || argc>5) throw std::runtime_error("pass slots, manifest, mode and optional point");
    std::string mode = argv[3];
    if (mode!="raw" && mode!="compact" && mode!="restore" && mode!="short" && mode!="corrupt")
        throw std::runtime_error("unknown mode");
    int fd = open(argv[1], O_RDONLY);
    if (fd<0 || fcntl(fd,F_NOCACHE,1)<0) throw std::runtime_error("cannot open no-cache slot reader");
    std::ifstream in(argv[2]);
    uint64_t point,offset; uint32_t checksum;
    std::map<uint64_t,Window> windows;
    while(in>>point>>offset>>checksum) windows[point].push_back({offset,checksum,{},{}});
    if (!in.eof() || windows.size()!=4) throw std::runtime_error("invalid public record manifest");
    uint64_t bytes=0, latest=windows.rbegin()->first;
    for(auto &[boundary,window]: windows) {
        if(window.size()!=32) throw std::runtime_error("incomplete window");
        for (auto &page:window) {
            page.global.resize(globalSize);
            readBytes(fd,page.global,page.offset);
            bytes+=globalSize;
            if(mode=="raw" || boundary==latest) {
                page.local.resize(localSize);
                readBytes(fd,page.local,page.offset+globalSize);
                page.verify(page.local);
                bytes+=localSize;
            }
        }
    }
    printf("resident_payload_bytes %llu\n", (unsigned long long)bytes);
    if(mode=="raw" || mode=="compact") return 0;
    if(argc!=5) throw std::runtime_error("pass the earlier checkpoint to restore");
    auto &target=windows.at(std::stoull(argv[4]));
    if(!target.front().local.empty()) throw std::runtime_error("expected an older window");
    auto start=std::chrono::steady_clock::now();
    try { restore(target,fd,mode); }
    catch(const std::runtime_error &e) {
        if(mode=="restore") throw;
        for(auto &page:target) if(!page.local.empty()) throw std::runtime_error("partial window published");
        printf("rejected %s; published 0 pages\n",e.what()); return 0;
    }
    if(mode!="restore") throw std::runtime_error("fault was accepted");
    printf("restored_bytes %zu verified_pages %zu elapsed_ms %.3f\n",target.size()*localSize,target.size(),
           std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    close(fd);
    return 0;
} catch(const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return 1; }
