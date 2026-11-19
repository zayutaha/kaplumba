// Replay an exact list of file ranges on macOS; input rows are "offset length".
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    const bool separate = argc == 4 && std::string(argv[3]) == "separate";
    if (argc == 4 && !separate) return 2;
    const int readers = std::atoi(argv[2]);
    if (readers < 1 || readers > 64) return 2;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0 || fcntl(fd, F_NOCACHE, 1) < 0) { std::perror("open/nocache"); return 1; }
    std::vector<std::pair<off_t, size_t>> ranges;
    size_t largest = 0;
    uint64_t bytes = 0;
    off_t offset;
    size_t length;
    while (std::cin >> offset >> length) {
        if (offset < 0 || !length || length > 16*1024*1024) return 2;
        ranges.emplace_back(offset, length);
        bytes += length;
        largest = std::max(largest, length);
    }
    if (ranges.empty() || !std::cin.eof()) return 2;
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < readers; ++i) {
        threads.emplace_back([&] {
            const int handle = separate ? open(argv[1], O_RDONLY) : fd;
            if (handle < 0 || (separate && fcntl(handle, F_NOCACHE, 1) < 0)) {
                std::perror("reader open/nocache"); std::exit(1);
            }
            std::vector<char> buffer(largest);
            for (;;) {
                const auto index = next.fetch_add(1);
                if (index >= ranges.size()) break;
                const auto [at, size] = ranges[index];
                size_t done = 0;
                while (done < size) {
                    const auto got = pread(handle, buffer.data()+done, size-done, at+done);
                    if (got <= 0) { std::perror("short read"); std::exit(1); }
                    done += got;
                }
            }
            if (separate) close(handle);
        });
    }
    for (auto &thread : threads) thread.join();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::printf("%d %zu %llu %.6f %.4f\n", readers, ranges.size(),
                static_cast<unsigned long long>(bytes), seconds, bytes/seconds/1e9);
    close(fd);
}
