#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <compression.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <libproc.h>
#include <string>
#include <unistd.h>
#include <vector>

// 1. Exact compression round-trip on real checkpoint projection data
// 2. Deliberate sabotage / corruption test
// 3. Compression ratio and decompression rate benchmark

int main(int argc, char **argv) {
    const char *binPath = (argc > 1) ? argv[1] : "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin";
    int fd = open(binPath, O_RDONLY);
    if (fd < 0) {
        std::perror("open experts.bin");
        return 1;
    }

    // Sample 16 MiB of real packed expert projections from layer 0
    const size_t sampleBytes = 16 * 1024 * 1024;
    std::vector<uint8_t> original(sampleBytes);
    ssize_t n = pread(fd, original.data(), sampleBytes, 0);
    close(fd);
    if (n != (ssize_t)sampleBytes) {
        std::perror("read sample");
        return 1;
    }

    std::printf("Loaded %zu bytes of real expert weights from %s\n", sampleBytes, binPath);

    // Test with LZFSE and LZ4
    struct CodecTest {
        const char *name;
        compression_algorithm alg;
    };
    CodecTest codecs[] = {
        {"LZFSE", COMPRESSION_LZFSE},
        {"LZ4", COMPRESSION_LZ4}
    };

    std::vector<uint8_t> compressed(sampleBytes + 65536);
    std::vector<uint8_t> decompressed(sampleBytes);

    for (const auto &c : codecs) {
        // Compress
        auto t0 = std::chrono::steady_clock::now();
        size_t cSize = compression_encode_buffer(compressed.data(), compressed.size(),
                                                 original.data(), sampleBytes,
                                                 nullptr, c.alg);
        auto t1 = std::chrono::steady_clock::now();
        if (cSize == 0) {
            std::fprintf(stderr, "%s compression failed\n", c.name);
            return 1;
        }

        double cRatio = (double)sampleBytes / (double)cSize;
        double compSec = std::chrono::duration<double>(t1 - t0).count();

        // Decompress
        auto t2 = std::chrono::steady_clock::now();
        size_t dSize = compression_decode_buffer(decompressed.data(), sampleBytes,
                                                 compressed.data(), cSize,
                                                 nullptr, c.alg);
        auto t3 = std::chrono::steady_clock::now();
        double decompSec = std::chrono::duration<double>(t3 - t2).count();
        double decompRate = ((double)sampleBytes / 1e9) / decompSec;

        // Verify exact reconstruction
        bool exactMatch = (dSize == sampleBytes) && (std::memcmp(original.data(), decompressed.data(), sampleBytes) == 0);
        std::printf("[%s] Compressed: %zu -> %zu (ratio: %.4fx), Decomp: %.4f GB/s, Exact Match: %s\n",
                    c.name, sampleBytes, cSize, cRatio, decompRate, exactMatch ? "PASS" : "FAIL");
        if (!exactMatch) {
            std::fprintf(stderr, "Exact match verification failed for %s!\n", c.name);
            return 1;
        }

        // Sabotage test: deliberately flip a bit in compressed stream
        std::vector<uint8_t> corrupted = compressed;
        corrupted[cSize / 2] ^= 0x55; // corrupt middle byte

        std::vector<uint8_t> corruptedDst(sampleBytes, 0);
        size_t corruptedDSize = compression_decode_buffer(corruptedDst.data(), sampleBytes,
                                                          corrupted.data(), cSize,
                                                          nullptr, c.alg);
        bool sabotageCaught = (corruptedDSize != sampleBytes) ||
                              (std::memcmp(original.data(), corruptedDst.data(), sampleBytes) != 0);
        std::printf("[%s Sabotage] Bit flip in compressed stream detected: %s (returned_size=%zu vs expected=%zu)\n",
                    c.name, sabotageCaught ? "YES (PASS)" : "NO (FAIL)", corruptedDSize, sampleBytes);
        if (!sabotageCaught) {
            std::fprintf(stderr, "Sabotage test FAILED: corrupt payload passed through unnoticed!\n");
            return 1;
        }
    }

    return 0;
}
