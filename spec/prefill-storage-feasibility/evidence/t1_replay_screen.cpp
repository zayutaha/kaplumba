#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <libproc.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct RusageSnap {
    uint64_t disk_bytes;
    uint64_t phys_footprint;
};

static RusageSnap getRusage() {
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) == 0) {
        return {ri.ri_diskio_bytesread, ri.ri_phys_footprint};
    }
    return {0, 0};
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <file> <readers> <mode: ranges|strided|sequential> [ranges_file]\n", argv[0]);
        return 2;
    }
    const std::string filePath = argv[1];
    const int readers = std::atoi(argv[2]);
    const std::string mode = argv[3];

    if (readers < 1 || readers > 64) return 2;

    int fd = open(filePath.c_str(), O_RDONLY);
    if (fd < 0 || fcntl(fd, F_NOCACHE, 1) < 0) {
        std::perror("open/nocache");
        return 1;
    }

    struct stat st;
    if (fstat(fd, &st) < 0) {
        std::perror("fstat");
        return 1;
    }
    const uint64_t fileSize = st.st_size;

    std::vector<std::pair<off_t, size_t>> ranges;
    size_t largest = 0;
    uint64_t totalLogical = 0;

    if (mode == "ranges") {
        std::istream *in = &std::cin;
        std::ifstream fileIn;
        if (argc >= 5) {
            fileIn.open(argv[4]);
            if (!fileIn.is_open()) {
                std::perror("open ranges file");
                return 1;
            }
            in = &fileIn;
        }
        off_t off;
        size_t len;
        while (*in >> off >> len) {
            ranges.emplace_back(off, len);
            totalLogical += len;
            largest = std::max(largest, len);
        }
    } else if (mode == "strided" || mode == "sequential") {
        const size_t req = 4 * 1024 * 1024;
        largest = req;
        const int nt = readers;
        const size_t stride = req * nt;
        const int count = 213; // matches x1_assay
        for (int tid = 0; tid < nt; ++tid) {
            for (int j = 0; j < count; ++j) {
                off_t off = 0;
                if (mode == "strided") {
                    off = (off_t)(((uint64_t)tid + (uint64_t)j * nt) * stride % (fileSize - req));
                } else {
                    off = (off_t)(((uint64_t)tid + (uint64_t)j * nt) * req % (fileSize - req));
                }
                ranges.emplace_back(off, req);
                totalLogical += req;
            }
        }
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 2;
    }

    if (ranges.empty()) {
        std::fprintf(stderr, "No ranges to read\n");
        return 2;
    }

    const auto ruBefore = getRusage();
    std::atomic<size_t> nextIndex{0};
    std::vector<std::thread> threads;

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < readers; ++i) {
        threads.emplace_back([&] {
            std::vector<char> buffer(largest);
            for (;;) {
                size_t idx = nextIndex.fetch_add(1);
                if (idx >= ranges.size()) break;
                const auto [at, size] = ranges[idx];
                size_t done = 0;
                while (done < size) {
                    ssize_t got = pread(fd, buffer.data() + done, size - done, at + done);
                    if (got <= 0) {
                        std::perror("pread failed");
                        std::exit(1);
                    }
                    done += got;
                }
            }
        });
    }

    for (auto &t : threads) t.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto ruAfter = getRusage();

    close(fd);

    const uint64_t physBytes = (ruAfter.disk_bytes >= ruBefore.disk_bytes) ? (ruAfter.disk_bytes - ruBefore.disk_bytes) : 0;
    const double gbLogical = (double)totalLogical / 1e9;
    const double gbPhys = (double)physBytes / 1e9;
    const double rateLogical = gbLogical / elapsed;
    const double ratePhys = gbPhys / elapsed;

    // Output JSON
    std::printf("{\"mode\":\"%s\",\"readers\":%d,\"ranges\":%zu,\"logical_bytes\":%llu,\"phys_bytes\":%llu,\"seconds\":%.6f,\"logical_rate_gbps\":%.4f,\"phys_rate_gbps\":%.4f,\"peak_footprint\":%llu}\n",
                mode.c_str(), readers, ranges.size(),
                (unsigned long long)totalLogical, (unsigned long long)physBytes,
                elapsed, rateLogical, ratePhys, (unsigned long long)ruAfter.phys_footprint);
    return 0;
}
