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

struct RunResult {
    std::string role; // "control" or "candidate"
    int pair_index;
    int readers;
    size_t range_count;
    uint64_t logical_bytes;
    uint64_t physical_bytes;
    double seconds;
    double logical_rate_gbps;
    double physical_rate_gbps;
    uint64_t peak_phys_footprint;
};

static RunResult executeReplay(const std::string &role, int pairIndex,
                             const std::string &filePath, int readers,
                             const std::vector<std::pair<off_t, size_t>> &ranges) {
    int fd = open(filePath.c_str(), O_RDONLY);
    if (fd < 0 || fcntl(fd, F_NOCACHE, 1) < 0) {
        std::perror("open/nocache");
        std::exit(1);
    }

    size_t largest = 0;
    uint64_t totalLogical = 0;
    for (const auto &[at, len] : ranges) {
        totalLogical += len;
        largest = std::max(largest, len);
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

    return {
        role,
        pairIndex,
        readers,
        ranges.size(),
        totalLogical,
        physBytes,
        elapsed,
        gbLogical / elapsed,
        gbPhys / elapsed,
        ruAfter.phys_footprint
    };
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <bin_path> <ranges_file> <candidate_bytes> [readers=32]\n", argv[0]);
        return 2;
    }
    const std::string binPath = argv[1];
    const std::string rangesPath = argv[2];
    const uint64_t candidateBytes = std::strtoull(argv[3], nullptr, 10);
    const int readers = (argc >= 5) ? std::atoi(argv[4]) : 32;

    // Load control ranges
    std::ifstream fileIn(rangesPath);
    if (!fileIn.is_open()) {
        std::perror("open ranges file");
        return 1;
    }
    std::vector<std::pair<off_t, size_t>> controlRanges;
    off_t off;
    size_t len;
    while (fileIn >> off >> len) {
        controlRanges.emplace_back(off, len);
    }
    fileIn.close();

    // Prepare candidate ranges (contiguous 4 MiB sequential chunks up to candidateBytes)
    std::vector<std::pair<off_t, size_t>> candidateRanges;
    uint64_t cur = 0;
    const size_t chunkSize = 4 * 1024 * 1024;
    while (cur < candidateBytes) {
        size_t sz = std::min((uint64_t)chunkSize, candidateBytes - cur);
        candidateRanges.emplace_back((off_t)cur, sz);
        cur += sz;
    }

    std::printf("Starting 5 alternating pairs (readers=%d)...\n", readers);
    std::printf("Control: %zu ranges, %llu bytes\n", controlRanges.size(), (unsigned long long)42103390208ULL);
    std::printf("Candidate: %zu ranges, %llu bytes\n", candidateRanges.size(), (unsigned long long)candidateBytes);

    std::vector<RunResult> allResults;

    for (int pair = 1; pair <= 5; ++pair) {
        // Run Control
        auto resControl = executeReplay("control", pair, binPath, readers, controlRanges);
        std::printf("Pair %d [CONTROL  ] sec=%.3f phys_rate=%.3f GB/s phys_gb=%.3f footprint=%.1f MB\n",
                    pair, resControl.seconds, resControl.physical_rate_gbps,
                    resControl.physical_bytes / 1e9, resControl.peak_phys_footprint / 1e6);
        allResults.push_back(resControl);

        // Run Candidate
        auto resCandidate = executeReplay("candidate", pair, binPath, readers, candidateRanges);
        std::printf("Pair %d [CANDIDATE] sec=%.3f phys_rate=%.3f GB/s phys_gb=%.3f footprint=%.1f MB\n",
                    pair, resCandidate.seconds, resCandidate.physical_rate_gbps,
                    resCandidate.physical_bytes / 1e9, resCandidate.peak_phys_footprint / 1e6);
        allResults.push_back(resCandidate);
    }

    // Output JSON
    std::ofstream jsonOut("spec/prefill-storage-feasibility/evidence/t4_paired_benchmark.json");
    jsonOut << "[\n";
    for (size_t i = 0; i < allResults.size(); ++i) {
        const auto &r = allResults[i];
        jsonOut << "  {\n"
                << "    \"role\": \"" << r.role << "\",\n"
                << "    \"pair\": " << r.pair_index << ",\n"
                << "    \"readers\": " << r.readers << ",\n"
                << "    \"ranges\": " << r.range_count << ",\n"
                << "    \"logical_bytes\": " << r.logical_bytes << ",\n"
                << "    \"physical_bytes\": " << r.physical_bytes << ",\n"
                << "    \"seconds\": " << r.seconds << ",\n"
                << "    \"logical_rate_gbps\": " << r.logical_rate_gbps << ",\n"
                << "    \"physical_rate_gbps\": " << r.physical_rate_gbps << ",\n"
                << "    \"peak_phys_footprint\": " << r.peak_phys_footprint << "\n"
                << "  }" << (i + 1 < allResults.size() ? ",\n" : "\n");
    }
    jsonOut << "]\n";
    jsonOut.close();

    std::printf("Saved results to spec/prefill-storage-feasibility/evidence/t4_paired_benchmark.json\n");
    return 0;
}
