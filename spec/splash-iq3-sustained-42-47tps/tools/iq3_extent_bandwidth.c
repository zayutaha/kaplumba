#define _DARWIN_C_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Random-read bandwidth for a configurable extent size.
 * The existing T7.3x harness fixed the extent at 1 MiB.  This variant keeps
 * the same deterministic, non-repeating block walk but accepts the extent
 * size in KiB so the actual IQ3_S projection sizes (528-928 KiB) and a
 * coalesced ~2.1 MiB expert extent can be compared on the same shards. */

typedef struct {
  int fd1, fd2;
  uint64_t size1, total_blocks, step, block_bytes, blocks_to_read;
  _Atomic uint64_t next;
  _Atomic uint64_t done_bytes;
  _Atomic int failed;
} Work;

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b) { uint64_t t = a % b; a = b; b = t; }
  return a;
}

static void *worker(void *arg) {
  Work *w = arg;
  void *buffer = NULL;
  if (posix_memalign(&buffer, 4096, w->block_bytes) != 0) {
    atomic_store(&w->failed, 1);
    return NULL;
  }
  for (;;) {
    uint64_t i = atomic_fetch_add(&w->next, 1);
    if (i >= w->blocks_to_read) break;
    uint64_t block = (i * w->step) % w->total_blocks;
    uint64_t offset = block * w->block_bytes;
    int fd = offset < w->size1 ? w->fd1 : w->fd2;
    off_t file_offset = (off_t)(offset < w->size1 ? offset : offset - w->size1);
    ssize_t got = pread(fd, buffer, w->block_bytes, file_offset);
    if (got != (ssize_t)w->block_bytes) {
      atomic_store(&w->failed, 1);
      break;
    }
    atomic_fetch_add(&w->done_bytes, (uint64_t)got);
  }
  free(buffer);
  return NULL;
}

static double seconds(struct timespec a, struct timespec b) {
  return (double)(b.tv_sec-a.tv_sec) + (double)(b.tv_nsec-a.tv_nsec)/1e9;
}

int main(int argc, char **argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: %s FILE1 FILE2 THREADS EXTENT_KIB GIB_PER_ARM\n", argv[0]);
    return 2;
  }
  const char *paths[2] = {argv[1], argv[2]};
  int fds[2]; struct stat st[2];
  for (int i=0;i<2;i++) {
    fds[i] = open(paths[i], O_RDONLY);
    if (fds[i] < 0 || fstat(fds[i], &st[i]) != 0 || fcntl(fds[i], F_NOCACHE, 1) != 0) {
      perror("open/fstat/F_NOCACHE"); return 1;
    }
  }
  unsigned threads = (unsigned)strtoul(argv[3], NULL, 10);
  uint64_t extent_kib = strtoull(argv[4], NULL, 10);
  uint64_t gib = strtoull(argv[5], NULL, 10);
  if (!extent_kib || extent_kib > 65536) return 2;
  const uint64_t block_bytes = extent_kib * 1024ULL;
  uint64_t total_bytes = (uint64_t)st[0].st_size + (uint64_t)st[1].st_size;
  uint64_t total_blocks = total_bytes / block_bytes;
  uint64_t read_blocks = (gib * (1ULL<<30)) / block_bytes;
  if (!threads || !gib || read_blocks > total_blocks) return 2;
  Work w = {.fd1=fds[0], .fd2=fds[1], .size1=(uint64_t)st[0].st_size,
            .total_blocks=total_blocks, .block_bytes=block_bytes,
            .blocks_to_read=read_blocks};
  w.step = 7919;
  while (gcd_u64(w.step, total_blocks) != 1) w.step += 2;
  pthread_t *ids = calloc(threads, sizeof(*ids));
  if (!ids) return 1;
  struct timespec begin, end;
  clock_gettime(CLOCK_MONOTONIC, &begin);
  for (unsigned i=0;i<threads;i++) if (pthread_create(&ids[i], NULL, worker, &w) != 0) return 1;
  for (unsigned i=0;i<threads;i++) pthread_join(ids[i], NULL);
  clock_gettime(CLOCK_MONOTONIC, &end);
  uint64_t bytes = atomic_load(&w.done_bytes);
  double elapsed = seconds(begin, end);
  printf("threads=%u extent_kib=%llu bytes=%llu elapsed_s=%.6f throughput_GBps=%.4f status=%s\n",
         threads, (unsigned long long)extent_kib, (unsigned long long)bytes, elapsed,
         (double)bytes/elapsed/1e9, atomic_load(&w.failed) ? "FAIL" : "PASS");
  close(fds[0]); close(fds[1]); free(ids);
  return atomic_load(&w.failed) ? 1 : 0;
}
