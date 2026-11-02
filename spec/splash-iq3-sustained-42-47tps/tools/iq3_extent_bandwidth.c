#define _DARWIN_C_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Random-read bandwidth for two concatenated regular-file extents. The timed
 * pass measures pread throughput only. A second, untimed pass hashes every
 * returned byte and reports its physical-byte count separately. */

typedef struct {
  int fd1, fd2;
  uint64_t size1, total_bytes, total_blocks, step, block_bytes, blocks_to_read;
  _Atomic uint64_t next;
  _Atomic uint64_t done_bytes;
  _Atomic int failed;
  _Atomic int error_code;
} Work;

enum {
  WORKER_OK = 0,
  WORKER_ALLOC_FAILED = 1,
  WORKER_READ_FAILED = 2,
  WORKER_THREAD_FAILED = 3
};

static int parse_u64(const char *text, uint64_t *out) {
  if (text == NULL || *text == '\0' || out == NULL) return -1;
  for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
    if (*p < '0' || *p > '9') return -1;
  }
  errno = 0;
  char *end = NULL;
  unsigned long long value = strtoull(text, &end, 10);
  if (errno == ERANGE || end == text || *end != '\0') return -1;
  *out = (uint64_t)value;
  return 0;
}

#ifndef IQ3_EXTENT_BANDWIDTH_NO_MAIN
static const char *worker_error_name(int code) {
  switch (code) {
    case WORKER_ALLOC_FAILED: return "buffer-allocation-failed";
    case WORKER_READ_FAILED: return "short-read-or-io-error";
    case WORKER_THREAD_FAILED: return "thread-create-or-join-failed";
    default: return "none";
  }
}
#endif

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b != 0) {
    uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static uint64_t multiply_mod(uint64_t a, uint64_t b, uint64_t modulus) {
#if defined(__SIZEOF_INT128__)
  return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % modulus);
#else
  uint64_t result = 0;
  a %= modulus;
  while (b != 0) {
    if (b & 1) result = result >= modulus - a ? result - (modulus - a) : result + a;
    b >>= 1;
    if (b != 0) a = a >= modulus - a ? a - (modulus - a) : a + a;
  }
  return result;
#endif
}

static int pread_exact(int fd, void *buffer, uint64_t count, uint64_t offset) {
  unsigned char *bytes = (unsigned char *)buffer;
  uint64_t done = 0;
  while (done < count) {
    if (offset > (uint64_t)INT64_MAX - done) {
      errno = EOVERFLOW;
      return -1;
    }
    ssize_t got = pread(fd, bytes + done, (size_t)(count - done),
                        (off_t)(offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) return -1;
    if (got == 0) {
      errno = EIO;
      return -1;
    }
    done += (uint64_t)got;
  }
  return 0;
}

/* Read from the logical concatenation [file1 || file2]. Extents may cross the
 * file boundary, but both file sizes and each extent are 4 KiB aligned for
 * F_NOCACHE-compatible I/O. */
static int pread_logical(const Work *work, void *buffer, uint64_t count,
                         uint64_t logical_offset) {
  if (logical_offset > work->total_bytes ||
      count > work->total_bytes - logical_offset) {
    errno = EINVAL;
    return -1;
  }
  unsigned char *bytes = (unsigned char *)buffer;
  uint64_t remaining = count;
  uint64_t position = logical_offset;
  if (position < work->size1) {
    uint64_t first_count = work->size1 - position;
    if (first_count > remaining) first_count = remaining;
    if (pread_exact(work->fd1, bytes, first_count, position) != 0) return -1;
    bytes += first_count;
    remaining -= first_count;
    position = 0;
  } else {
    position -= work->size1;
  }
  if (remaining != 0 && pread_exact(work->fd2, bytes, remaining, position) != 0)
    return -1;
  return 0;
}

static void set_worker_error(Work *work, int error_code) {
  int expected = 0;
  if (atomic_compare_exchange_strong(&work->error_code, &expected, error_code))
    atomic_store(&work->failed, 1);
}

static void *worker(void *arg) {
  Work *work = (Work *)arg;
  void *buffer = NULL;
  if (posix_memalign(&buffer, 4096, (size_t)work->block_bytes) != 0) {
    set_worker_error(work, WORKER_ALLOC_FAILED);
    return NULL;
  }
  for (;;) {
    uint64_t i = atomic_fetch_add(&work->next, 1);
    if (i >= work->blocks_to_read || atomic_load(&work->failed)) break;
    uint64_t block = work->total_blocks == 1 ? 0 :
                     multiply_mod(i, work->step, work->total_blocks);
    uint64_t offset = block * work->block_bytes;
    if (pread_logical(work, buffer, work->block_bytes, offset) != 0) {
      set_worker_error(work, WORKER_READ_FAILED);
      break;
    }
    atomic_fetch_add(&work->done_bytes, work->block_bytes);
  }
  free(buffer);
  return NULL;
}

static double seconds(struct timespec a, struct timespec b) {
  return (double)(b.tv_sec - a.tv_sec) +
         (double)(b.tv_nsec - a.tv_nsec) / 1e9;
}

static uint64_t fnv1a_update(uint64_t hash, const unsigned char *bytes,
                             uint64_t count) {
  const uint64_t prime = UINT64_C(1099511628211);
  for (uint64_t i = 0; i < count; ++i) {
    hash ^= bytes[i];
    hash *= prime;
  }
  return hash;
}

static int hash_pass(const Work *work, uint64_t *hash_out) {
  void *buffer = NULL;
  if (posix_memalign(&buffer, 4096, (size_t)work->block_bytes) != 0) return -1;
  uint64_t hash = UINT64_C(14695981039346656037);
  for (uint64_t i = 0; i < work->blocks_to_read; ++i) {
    uint64_t block = work->total_blocks == 1 ? 0 :
                     multiply_mod(i, work->step, work->total_blocks);
    uint64_t offset = block * work->block_bytes;
    if (pread_logical(work, buffer, work->block_bytes, offset) != 0) {
      free(buffer);
      return -1;
    }
    hash = fnv1a_update(hash, (const unsigned char *)buffer, work->block_bytes);
  }
  free(buffer);
  *hash_out = hash;
  return 0;
}

#ifndef IQ3_EXTENT_BANDWIDTH_NO_MAIN
static void close_if_open(int fd) {
  if (fd >= 0) close(fd);
}

static int fail_usage(const char *program) {
  fprintf(stderr,
          "usage: %s FILE1 FILE2 THREADS EXTENT_KIB GIB_TO_READ\n"
          "   or: %s FILE1 FILE2 THREADS EXTENT_KIB --bytes BYTES_TO_READ\n",
          program, program);
  return 2;
}

int main(int argc, char **argv) {
  if (argc != 6 && argc != 7) return fail_usage(argv[0]);
  uint64_t thread_count = 0, extent_kib = 0, requested_bytes = 0;
  if (parse_u64(argv[3], &thread_count) != 0 || thread_count == 0 || thread_count > 1024 ||
      parse_u64(argv[4], &extent_kib) != 0 || extent_kib == 0 || extent_kib > 65536)
    return fail_usage(argv[0]);
  uint64_t block_bytes = extent_kib * UINT64_C(1024);
  if (block_bytes % 4096 != 0) {
    fprintf(stderr, "extent must be a multiple of 4 KiB for F_NOCACHE\n");
    return 2;
  }
  if (argc == 6) {
    uint64_t gib = 0;
    if (parse_u64(argv[5], &gib) != 0 || gib < 8 ||
        gib > UINT64_MAX / (UINT64_C(1) << 30))
      return fail_usage(argv[0]);
    requested_bytes = gib * (UINT64_C(1) << 30);
  } else {
    if (strcmp(argv[5], "--bytes") != 0 || parse_u64(argv[6], &requested_bytes) != 0 ||
        requested_bytes == 0) return fail_usage(argv[0]);
  }
  if (requested_bytes % block_bytes != 0) {
    fprintf(stderr, "read byte count must be a positive multiple of extent size\n");
    return 2;
  }

  int fds[2] = {-1, -1};
  struct stat st[2];
  for (int i = 0; i < 2; ++i) {
    fds[i] = open(argv[i + 1], O_RDONLY);
    if (fds[i] < 0) {
      perror("open input file");
      close_if_open(fds[0]);
      close_if_open(fds[1]);
      return 1;
    }
    if (fstat(fds[i], &st[i]) != 0) {
      perror("fstat input file");
      close_if_open(fds[0]);
      close_if_open(fds[1]);
      return 1;
    }
    if (!S_ISREG(st[i].st_mode) || st[i].st_size <= 0) {
      fprintf(stderr, "input files must be nonempty regular files\n");
      close_if_open(fds[0]);
      close_if_open(fds[1]);
      return 2;
    }
    if (fcntl(fds[i], F_NOCACHE, 1) != 0) {
      perror("fcntl F_NOCACHE");
      close_if_open(fds[0]);
      close_if_open(fds[1]);
      return 1;
    }
  }
  uint64_t size1 = (uint64_t)st[0].st_size;
  uint64_t size2 = (uint64_t)st[1].st_size;
  if (size1 % 4096 != 0 || size2 % 4096 != 0) {
    fprintf(stderr, "input file sizes must be multiples of 4 KiB\n");
    close_if_open(fds[0]);
    close_if_open(fds[1]);
    return 2;
  }
  if (size1 > UINT64_MAX - size2 || size1 + size2 > (uint64_t)INT64_MAX) {
    fprintf(stderr, "combined input size overflows supported file offsets\n");
    close_if_open(fds[0]);
    close_if_open(fds[1]);
    return 2;
  }
  uint64_t total_bytes = size1 + size2;
  uint64_t total_blocks = total_bytes / block_bytes;
  uint64_t blocks_to_read = requested_bytes / block_bytes;
  if (total_blocks == 0 || blocks_to_read == 0 || blocks_to_read > total_blocks) {
    fprintf(stderr, "requested reads exceed complete extents in the input files\n");
    close_if_open(fds[0]);
    close_if_open(fds[1]);
    return 2;
  }

  uint64_t step = total_blocks > 1 ? UINT64_C(7919) % total_blocks : 0;
  if (total_blocks > 1 && step == 0) step = 1;
  while (total_blocks > 1 && gcd_u64(step, total_blocks) != 1) {
    step = (step + 1) % total_blocks;
    if (step == 0) step = 1;
  }
  Work work = {.fd1 = fds[0], .fd2 = fds[1], .size1 = size1,
               .total_bytes = total_bytes, .total_blocks = total_blocks,
               .step = step, .block_bytes = block_bytes,
               .blocks_to_read = blocks_to_read};
  atomic_init(&work.next, 0);
  atomic_init(&work.done_bytes, 0);
  atomic_init(&work.failed, 0);
  atomic_init(&work.error_code, 0);

  pthread_t *ids = calloc((size_t)thread_count, sizeof(*ids));
  if (ids == NULL) {
    perror("calloc");
    close_if_open(fds[0]);
    close_if_open(fds[1]);
    return 1;
  }
  struct timespec begin, end;
  if (clock_gettime(CLOCK_MONOTONIC, &begin) != 0) {
    perror("clock_gettime");
    free(ids);
    close_if_open(fds[0]);
    close_if_open(fds[1]);
    return 1;
  }
  uint64_t created = 0;
  for (; created < thread_count; ++created) {
    int error = pthread_create(&ids[created], NULL, worker, &work);
    if (error != 0) {
      errno = error;
      perror("pthread_create");
      set_worker_error(&work, WORKER_THREAD_FAILED);
      break;
    }
  }
  for (uint64_t i = 0; i < created; ++i) {
    int error = pthread_join(ids[i], NULL);
    if (error != 0) {
      errno = error;
      perror("pthread_join");
      set_worker_error(&work, WORKER_THREAD_FAILED);
    }
  }
  end = begin;
  if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
    perror("clock_gettime");
    set_worker_error(&work, WORKER_READ_FAILED);
  }
  uint64_t measured_bytes = atomic_load(&work.done_bytes);
  double elapsed = seconds(begin, end);
  uint64_t hash = 0;
  int hash_ok = !atomic_load(&work.failed) && hash_pass(&work, &hash) == 0;
  if (!hash_ok && !atomic_load(&work.failed)) {
    perror("hash verification read");
    set_worker_error(&work, WORKER_READ_FAILED);
  }
  int failed = atomic_load(&work.failed) || !hash_ok || measured_bytes != requested_bytes;
  if (failed) {
    int code = atomic_load(&work.error_code);
    fprintf(stderr, "extent benchmark failed: worker_error=%s measured_bytes=%" PRIu64
                    " requested_bytes=%" PRIu64 " hash_ok=%d\n",
            worker_error_name(code), measured_bytes, requested_bytes, hash_ok);
  } else {
    printf("threads=%" PRIu64 " extent_kib=%" PRIu64 " measured_bytes=%" PRIu64
           " verification_bytes=%" PRIu64 " physical_bytes=%" PRIu64
           " timed_pass=pread_only elapsed_s=%.6f throughput_GBps=%.4f"
           " hash_pass=full_unscored_pread hash_fnv1a64=%016" PRIx64
           " status=PASS\n",
           thread_count, extent_kib, measured_bytes, requested_bytes,
           measured_bytes + requested_bytes, elapsed,
           elapsed > 0 ? (double)measured_bytes / elapsed / 1e9 : 0.0, hash);
  }
  free(ids);
  close_if_open(fds[0]);
  close_if_open(fds[1]);
  return failed ? 1 : 0;
}
#endif
