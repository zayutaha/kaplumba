#define IQ3_EXTENT_BANDWIDTH_NO_MAIN
#include "../tools/iq3_extent_bandwidth.c"
#include <assert.h>
#include <fcntl.h>

static int make_file(char *path, const unsigned char *data, size_t size) {
  int fd = mkstemp(path);
  assert(fd >= 0);
  size_t done = 0;
  while (done < size) {
    ssize_t put = write(fd, data + done, size - done);
    assert(put > 0);
    done += (size_t)put;
  }
  return fd;
}

int main(void) {
  uint64_t number = 0;
  assert(parse_u64("0", &number) == 0 && number == 0);
  assert(parse_u64("18446744073709551615", &number) == 0 && number == UINT64_MAX);
  assert(parse_u64("-1", &number) != 0);
  assert(parse_u64("+1", &number) != 0);
  assert(parse_u64("1x", &number) != 0);
  assert(parse_u64("18446744073709551616", &number) != 0);
  assert(gcd_u64(7919, 4) == 1);
  assert(multiply_mod(UINT64_MAX, UINT64_MAX, 17) == 0);
  assert(seconds((struct timespec){.tv_sec = 1},
                 (struct timespec){.tv_sec = 2, .tv_nsec = 500000000}) == 1.5);

  const size_t first_size = 3 * 4096;
  const size_t second_size = 5 * 4096;
  unsigned char *first = malloc(first_size);
  unsigned char *second = malloc(second_size);
  assert(first != NULL && second != NULL);
  for (size_t i = 0; i < first_size; ++i) first[i] = (unsigned char)((i * 3 + 7) & 255);
  for (size_t i = 0; i < second_size; ++i) second[i] = (unsigned char)((i * 5 + 11) & 255);
  char path1[] = "/tmp/iq3-ext-first-XXXXXX";
  char path2[] = "/tmp/iq3-ext-second-XXXXXX";
  int fd1 = make_file(path1, first, first_size);
  int fd2 = make_file(path2, second, second_size);

  Work work = {.fd1 = fd1, .fd2 = fd2, .size1 = first_size,
               .total_bytes = first_size + second_size, .total_blocks = 4,
               .step = 3, .block_bytes = 2 * 4096, .blocks_to_read = 4};
  atomic_init(&work.next, 0);
  atomic_init(&work.done_bytes, 0);
  atomic_init(&work.failed, 0);
  atomic_init(&work.error_code, 0);

  /* Logical block 1 spans the two files and must be read exactly. */
  unsigned char crossing[2 * 4096];
  assert(pread_logical(&work, crossing, sizeof(crossing), 2 * 4096) == 0);
  assert(memcmp(crossing, first + 2 * 4096, 4096) == 0);
  assert(memcmp(crossing + 4096, second, 4096) == 0);

  void *aligned = NULL;
  assert(posix_memalign(&aligned, 4096, work.block_bytes) == 0);
  assert(pread_exact(fd1, aligned, 4096, 0) == 0);
  assert(memcmp(aligned, first, 4096) == 0);
  assert(pread_exact(fd1, aligned, 4096, first_size) != 0);
  assert(pread_logical(&work, aligned, 4096, work.total_bytes) != 0);
  free(aligned);

  /* The normal worker completes each requested extent once. */
  worker(&work);
  assert(atomic_load(&work.failed) == 0);
  assert(atomic_load(&work.done_bytes) == 4 * work.block_bytes);
  uint64_t content_hash = 0;
  assert(hash_pass(&work, &content_hash) == 0);
  assert(content_hash != 0);

  /* A stale declared file size forces EOF; worker must report the short read. */
  Work short_work = {.fd1 = fd1, .fd2 = fd2, .size1 = first_size + 2 * 4096,
                     .total_bytes = first_size + second_size,
                     .total_blocks = 4, .step = 3,
                     .block_bytes = 2 * 4096, .blocks_to_read = 4};
  atomic_init(&short_work.next, 0);
  atomic_init(&short_work.done_bytes, 0);
  atomic_init(&short_work.failed, 0);
  atomic_init(&short_work.error_code, 0);
  worker(&short_work);
  assert(atomic_load(&short_work.failed) == 1);
  assert(atomic_load(&short_work.error_code) == WORKER_READ_FAILED);

  uint64_t h1 = fnv1a_update(UINT64_C(14695981039346656037),
                             (const unsigned char *)"abc", 3);
  uint64_t h2 = fnv1a_update(UINT64_C(14695981039346656037),
                             (const unsigned char *)"abd", 3);
  assert(h1 != h2);

  close(fd1);
  close(fd2);
  unlink(path1);
  unlink(path2);
  free(first);
  free(second);
  return 0;
}
