// SSD read-ceiling benchmark over a real GGUF shard. Pure C, no deps.
//   cc -O2 -o ssd_ceiling ssd_ceiling.c -lpthread
//   ssd_ceiling dump <gguf>
//   ssd_ceiling run <gguf> <out.csv> [--reps 3] [--filter substr] [--min-secs 3] [--min-gb 2] [--quick]
//   ssd_ceiling sanity <gguf>
//   ssd_ceiling summarize <in.csv>
#define _DARWIN_C_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mach/mach_time.h>

#define PAGE 16384ull
static uint64_t now_ns(void) {
  static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
  return mach_absolute_time() * tb.numer / tb.denom;
}
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }

// ---------------- GGUF ----------------
typedef struct { char name[160]; uint32_t type, nd; uint64_t dims[4], off, nbytes; } Tensor;
static Tensor *T; static uint64_t NT, data_start, file_size;
static uint8_t *hdr; static size_t hp;
static uint64_t rd(int n) { uint64_t v = 0; memcpy(&v, hdr + hp, n); hp += n; return v; }
static void skip_val(uint32_t t) {
  static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
  if (t == 8) { uint64_t l = rd(8); hp += l; }
  else if (t == 9) { uint32_t et = rd(4); uint64_t n = rd(8); for (uint64_t i = 0; i < n; i++) skip_val(et); }
  else hp += sz[t];
}
static int cmp_off(const void *a, const void *b) { uint64_t x = ((Tensor*)a)->off, y = ((Tensor*)b)->off; return x < y ? -1 : x > y; }
static uint64_t type_bytes(uint32_t t, uint64_t ne) {
  static const struct { int id, be, by; } tb[] = {{0,1,4},{1,1,2},{2,32,18},{3,32,20},{6,32,22},{7,32,24},{8,32,34},
    {10,256,84},{11,256,110},{12,256,144},{13,256,176},{14,256,210},{15,256,292},{16,256,66},{17,256,74},{18,256,98},
    {19,256,50},{20,32,18},{21,256,110},{22,256,82},{23,256,136},{28,1,8},{29,256,56},{30,1,2}};
  for (unsigned i = 0; i < sizeof tb / sizeof *tb; i++) if (tb[i].id == (int)t) return ne / tb[i].be * tb[i].by;
  return 0;
}
static void gguf_open(const char *path) {
  int fd = open(path, O_RDONLY); if (fd < 0) { perror("open"); exit(1); }
  struct stat st; fstat(fd, &st); file_size = st.st_size;
  size_t cap = 64u << 20; hdr = malloc(cap); ssize_t n = pread(fd, hdr, cap, 0); (void)n; close(fd);
  hp = 0; if (memcmp(hdr, "GGUF", 4)) { fprintf(stderr, "not gguf\n"); exit(1); } hp = 4;
  uint32_t ver = rd(4); NT = rd(8); uint64_t nkv = rd(8); uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    uint64_t kl = rd(8); char key[256] = {0}; memcpy(key, hdr + hp, kl < 255 ? kl : 255); hp += kl;
    uint32_t t = rd(4);
    if (!strcmp(key, "general.alignment") && t == 4) { align = rd(4); continue; }
    skip_val(t);
  }
  T = calloc(NT, sizeof *T);
  for (uint64_t i = 0; i < NT; i++) {
    uint64_t l = rd(8); memcpy(T[i].name, hdr + hp, l < 159 ? l : 159); hp += l;
    T[i].nd = rd(4); for (uint32_t d = 0; d < T[i].nd; d++) T[i].dims[d] = rd(8);
    T[i].type = rd(4); T[i].off = rd(8);
  }
  data_start = (hp + align - 1) / align * align;
  Tensor *s = malloc(NT * sizeof *T); memcpy(s, T, NT * sizeof *T); qsort(s, NT, sizeof *s, cmp_off);
  for (uint64_t i = 0; i < NT; i++) {
    uint64_t ne = 1; for (uint32_t d = 0; d < T[i].nd; d++) ne *= T[i].dims[d];
    T[i].nbytes = type_bytes(T[i].type, ne);
    uint64_t next = file_size - data_start;
    for (uint64_t j = 0; j < NT; j++) if (s[j].off > T[i].off) { next = s[j].off; break; }
    if (!T[i].nbytes) T[i].nbytes = next - T[i].off;
  }
  free(s); fprintf(stderr, "gguf v%u tensors=%llu data_start=%llu align=%llu size=%llu\n", ver,
    (unsigned long long)NT, (unsigned long long)data_start, (unsigned long long)align, (unsigned long long)file_size);
}

// expert table: per (layer,expert) 3 ranges
typedef struct { uint64_t off[3], len[3]; } Expert;
static Expert *EX; static int NL; static const int NE = 512;
static void build_experts(void) {
  const char *kind[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  NL = 0; for (uint64_t i = 0; i < NT; i++) { int l; char k[64]; if (sscanf(T[i].name, "blk.%d.%63s", &l, k) == 2 && !strcmp(k, kind[0]) && l + 1 > NL) NL = l + 1; }
  EX = calloc((size_t)NL * NE, sizeof *EX); int found = 0;
  for (int l = 0; l < NL; l++) for (int k = 0; k < 3; k++) {
    char nm[200]; snprintf(nm, sizeof nm, "blk.%d.%s", l, kind[k]); Tensor *t = NULL;
    for (uint64_t i = 0; i < NT; i++) if (!strcmp(T[i].name, nm)) t = &T[i];
    if (!t) continue; found++;
    if (t->dims[2] != (uint64_t)NE) { fprintf(stderr, "%s experts dim=%llu\n", nm, (unsigned long long)t->dims[2]); exit(1); }
    uint64_t per = t->nbytes / NE; if (per * NE != t->nbytes) { fprintf(stderr, "%s not divisible\n", nm); exit(1); }
    for (int e = 0; e < NE; e++) { Expert *x = &EX[l * NE + e]; x->off[k] = data_start + t->off + (uint64_t)e * per; x->len[k] = per; }
  }
  fprintf(stderr, "layers=%d expert tensors found=%d\n", NL, found);
  if (found != NL * 3) { fprintf(stderr, "missing expert tensors in this shard\n"); exit(1); }
}

// ---------------- cache residency check (mincore on a read-only mmap) ----------------
static uint8_t *map; static int fd_nc, fd_c;
static int resident(uint64_t off, uint64_t len) {
  uint64_t a = off / PAGE * PAGE, b = (off + len + PAGE - 1) / PAGE * PAGE; size_t n = (b - a) / PAGE;
  char vec[1024]; while (n) { size_t c = n > 1024 ? 1024 : n;
    if (mincore(map + a, c * PAGE, vec)) { perror("mincore"); exit(1); }
    for (size_t i = 0; i < c; i++) if (vec[i] & 1) return 1;
    a += c * PAGE; n -= c; }
  return 0;
}

// ---------------- op list + pool ----------------
typedef struct { uint64_t off, len; } Op;
typedef struct { Op *ops; size_t n; size_t gsize; /* barrier group size; 0 = none */ uint32_t *lat_ns; } Plan;
static Plan P; static int nthreads; static int use_nocache; static int cur_fd;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv_work = PTHREAD_COND_INITIALIZER, cv_done = PTHREAD_COND_INITIALIZER;
static size_t nextop, gend; static int active, stop_flag, quit_flag;
static uint64_t bytes_done, bytes_req_done, errors; static size_t ops_done; static uint64_t buflen;
static void *worker(void *arg) {
  (void)arg; void *buf; if (posix_memalign(&buf, PAGE, buflen)) exit(1); memset(buf, 1, buflen);
  pthread_mutex_lock(&mu);
  for (;;) {
    while (!quit_flag && !(nextop < gend && !stop_flag)) pthread_cond_wait(&cv_work, &mu);
    if (quit_flag) break;
    size_t i = nextop++; active++; pthread_mutex_unlock(&mu);
    uint64_t t0 = now_ns(); uint64_t got = 0; Op o = P.ops[i];
    while (got < o.len) { size_t want = o.len - got;
#ifdef SABOTAGE_SHORT
      if (want > PAGE) { want -= PAGE; ssize_t r0 = pread(cur_fd, buf, want, o.off); got = r0 > 0 ? r0 : 0; break; } /* sabotage: short read, harness must flag errors */
#endif
      ssize_t r = pread(cur_fd, (char*)buf + got, want, o.off + got); if (r <= 0) break; got += r; }
    uint64_t t1 = now_ns();
    pthread_mutex_lock(&mu);
    P.lat_ns[i] = (uint32_t)(t1 - t0) + 1; bytes_done += got; bytes_req_done += o.len; ops_done++; if (got != o.len) errors++;
    active--; if (active == 0 && (nextop >= gend || stop_flag)) pthread_cond_signal(&cv_done);
  }
  pthread_mutex_unlock(&mu); free(buf); return NULL;
}
static int cmpu32(const void *a, const void *b) { uint32_t x = *(uint32_t*)a, y = *(uint32_t*)b; return x < y ? -1 : x > y; }
typedef struct { double gbps, secs, p50us, p99us; uint64_t bytes, errors; size_t ops; } Res;
static Res execute(double min_secs, double min_gb) {
  uint64_t maxl = 0; for (size_t i = 0; i < P.n; i++) if (P.ops[i].len > maxl) maxl = P.ops[i].len;
  buflen = (maxl + PAGE - 1) / PAGE * PAGE;
  cur_fd = use_nocache ? fd_nc : fd_c;
  P.lat_ns = calloc(P.n, sizeof(uint32_t));
  nextop = 0; gend = 0; active = 0; stop_flag = 0; quit_flag = 0; bytes_done = bytes_req_done = errors = 0; ops_done = 0;
  pthread_t th[128]; for (int i = 0; i < nthreads; i++) pthread_create(&th[i], NULL, worker, NULL);
  usleep(20000); // let threads allocate buffers
  uint64_t t0 = now_ns(); size_t gs = P.gsize ? P.gsize : P.n;
  pthread_mutex_lock(&mu);
  for (size_t g = 0; g < P.n && !stop_flag; g += gs) {
    gend = g + gs < P.n ? g + gs : P.n; pthread_cond_broadcast(&cv_work);
    for (;;) {
      struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 3000000; if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
      if (active == 0 && nextop >= gend) break;
      if (active == 0 && stop_flag) break;
      pthread_cond_timedwait(&cv_done, &mu, &ts);
      double el = (now_ns() - t0) / 1e9;
      if (!stop_flag && el >= min_secs && bytes_done >= min_gb * 1e9) { stop_flag = 1; pthread_cond_broadcast(&cv_work); }
      if (active == 0 && (nextop >= gend || stop_flag)) break;
    }
    double el = (now_ns() - t0) / 1e9; if (el >= min_secs && bytes_done >= min_gb * 1e9) stop_flag = 1;
  }
  uint64_t t1 = now_ns(); quit_flag = 1; pthread_cond_broadcast(&cv_work); pthread_mutex_unlock(&mu);
  for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
  Res r = {0}; r.secs = (t1 - t0) / 1e9; r.bytes = bytes_done; r.errors = errors; r.ops = ops_done;
  if (bytes_done != bytes_req_done) r.errors += 1000000;           // short reads
  r.gbps = bytes_done / 1e9 / r.secs;
  uint32_t *v = malloc(P.n * 4); size_t m = 0; for (size_t i = 0; i < P.n; i++) if (P.lat_ns[i]) v[m++] = P.lat_ns[i] - 1;
  qsort(v, m, 4, cmpu32); if (m) { r.p50us = v[m / 2] / 1e3; r.p99us = v[(size_t)(m * 0.99)] / 1e3; }
  free(v); free(P.lat_ns); return r;
}

// ---------------- workloads ----------------
static size_t rejects;
static int cmp_op(const void *a, const void *b) { uint64_t x = ((Op*)a)->off, y = ((Op*)b)->off; return x < y ? -1 : x > y; }
// expert bursts. mode: 0 = today (3N ranges, issue order e0g,e0u,e0d,e1g...), 1 = sorted by offset, 2 = repack-sim: N x 2MB contiguous
static void plan_bursts(int N, int mode, uint64_t budget) {
  size_t per = mode == 2 ? N : 3 * N; uint64_t avg = mode == 2 ? (2u << 20) : (EX[0].len[0] * 3);
  size_t groups = budget / (avg * N) + 1; P.n = groups * per; P.ops = malloc(P.n * sizeof(Op)); P.gsize = per; size_t k = 0;
  for (size_t g = 0; g < groups; g++) {
    size_t base = k;
    for (int j = 0; j < N; j++) {
      for (;;) {
        if (mode == 2) { uint64_t len = 2u << 20; uint64_t o = data_start + rnd() % ((file_size - data_start - len) / PAGE) * PAGE;
          if (resident(o, len)) { rejects++; continue; } P.ops[k++] = (Op){o, len}; break; }
        Expert *x = &EX[rnd() % ((uint64_t)NL * NE)];
        if (resident(x->off[0], x->len[0]) || resident(x->off[1], x->len[1]) || resident(x->off[2], x->len[2])) { rejects++; continue; }
        for (int q = 0; q < 3; q++) P.ops[k++] = (Op){x->off[q], x->len[q]}; break;
      }
    }
    if (mode == 1) qsort(P.ops + base, per, sizeof(Op), cmp_op);
  }
}
static void plan_sweep(uint64_t size, uint64_t budget) {
  P.n = budget / size + 1; P.ops = malloc(P.n * sizeof(Op)); P.gsize = 0;
  uint64_t slots = (file_size - data_start) / size - 1;
  for (size_t i = 0; i < P.n;) { uint64_t o = data_start + (rnd() % slots) * size; if (resident(o, size)) { rejects++; continue; } P.ops[i++] = (Op){o, size}; }
}

// ---------------- driver ----------------
typedef struct { const char *wl; int N; uint64_t size; int qd; } Cfg;
static void sysinfo(const char *tag) {
  fprintf(stderr, "---- sysinfo %s ----\n", tag); fflush(stderr);
  system("top -l 1 -n 0 | grep PhysMem; sysctl -n vm.swapusage; pmset -g therm | grep -v '^Note: No' ; pmset -g therm | head -3 >/dev/null");
}
static char *smap;
// evict the whole file from the unified buffer cache without root: msync(MS_INVALIDATE) on a MAP_SHARED mapping (purge needs root)
static void evict(void) { if (msync(smap, file_size, MS_INVALIDATE)) perror("msync"); }
static void run_cfg(FILE *out, Cfg c, int nc, int rep, double ms, double mg) {
  evict();
  rejects = 0; use_nocache = nc; uint64_t budget = 14ull << 30;
  if (!strcmp(c.wl, "today")) { nthreads = 32; plan_bursts(c.N, 0, budget); }
  else if (!strcmp(c.wl, "sorted")) { nthreads = 32; plan_bursts(c.N, 1, budget); }
  else if (!strcmp(c.wl, "repack2M")) { nthreads = 32; plan_bursts(c.N, 2, budget); }
  else { nthreads = c.qd; plan_sweep(c.size, budget); }
  Res r = execute(ms, mg);
  fprintf(out, "%s,%d,%llu,%d,%d,%d,%llu,%.3f,%.4f,%.1f,%.1f,%zu,%zu,%llu\n", c.wl, c.N, (unsigned long long)c.size, c.qd, nc, rep,
    (unsigned long long)r.bytes, r.secs, r.gbps, r.p50us, r.p99us, r.ops, rejects, (unsigned long long)r.errors);
  fflush(out); fprintf(stderr, "rep%d %-9s N=%-2d size=%-8llu qd=%-2d nocache=%d  %.3f GB/s  p50=%.0fus p99=%.0fus  %.1fs %.2fGB rej=%zu err=%llu\n",
    rep, c.wl, c.N, (unsigned long long)c.size, c.qd, nc, r.gbps, r.p50us, r.p99us, r.secs, r.bytes / 1e9, rejects, (unsigned long long)r.errors);
  free(P.ops);
}
static void open_all(const char *path) {
  gguf_open(path); build_experts();
  fd_c = open(path, O_RDONLY); fd_nc = open(path, O_RDONLY); fcntl(fd_nc, F_NOCACHE, 1);
  map = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd_c, 0); smap = mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd_c, 0); if (map == MAP_FAILED) { perror("mmap"); exit(1); }
}
static int cfg_wanted(const char *name, const char *filter) { return !filter || strstr(name, filter); }

static int cmp_d(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return x < y ? -1 : x > y; }
static void summarize(const char *csv) {
  FILE *f = fopen(csv, "r"); char line[512]; fgets(line, sizeof line, f);
  typedef struct { char wl[16]; int N, qd, nc; uint64_t size; double g[16], p50[16], p99[16]; int n; } Row;
  static Row rows[2000]; int nr = 0;
  while (fgets(line, sizeof line, f)) {
    char wl[16]; int N, qd, nc, rep; unsigned long long size, bytes, errs; double secs, gb, p50, p99; size_t ops, rej;
    if (sscanf(line, "%15[^,],%d,%llu,%d,%d,%d,%llu,%lf,%lf,%lf,%lf,%zu,%zu,%llu", wl, &N, &size, &qd, &nc, &rep, &bytes, &secs, &gb, &p50, &p99, &ops, &rej, &errs) != 14) continue;
    Row *r = NULL; for (int i = 0; i < nr; i++) if (!strcmp(rows[i].wl, wl) && rows[i].N == N && rows[i].qd == qd && rows[i].nc == nc && rows[i].size == size) r = &rows[i];
    if (!r) { r = &rows[nr++]; strcpy(r->wl, wl); r->N = N; r->qd = qd; r->nc = nc; r->size = size; }
    if (r->n < 16) { r->g[r->n] = gb; r->p50[r->n] = p50; r->p99[r->n] = p99; r->n++; }
  }
  printf("| workload | N | size | QD/threads | F_NOCACHE | reps | median GB/s | min | max | p50 us (med) | p99 us (med) |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (int i = 0; i < nr; i++) { Row *r = &rows[i]; double g[16], a[16], b[16]; memcpy(g, r->g, sizeof g); memcpy(a, r->p50, sizeof a); memcpy(b, r->p99, sizeof b);
    qsort(g, r->n, 8, cmp_d); qsort(a, r->n, 8, cmp_d); qsort(b, r->n, 8, cmp_d);
    char sz[32]; if (r->size) snprintf(sz, 32, r->size >= (1u<<20) ? "%lluMB" : "%lluKB", (unsigned long long)(r->size >= (1u<<20) ? r->size >> 20 : r->size >> 10)); else strcpy(sz, "real-range");
    printf("| %s | %d | %s | %d | %s | %d | %.3f | %.3f | %.3f | %.0f | %.0f |\n", r->wl, r->N, sz, r->qd, r->nc ? "on" : "off", r->n, g[r->n / 2], g[0], g[r->n - 1], a[r->n / 2], b[r->n / 2]);
    }
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: see header\n"); return 2; }
  if (!strcmp(argv[1], "summarize")) { summarize(argv[2]); return 0; }
  if (!strcmp(argv[1], "dump")) { gguf_open(argv[2]);
    for (uint64_t i = 0; i < NT; i++) printf("%s type=%u dims=[%llu,%llu,%llu] off=%llu nbytes=%llu\n", T[i].name, T[i].type,
      (unsigned long long)T[i].dims[0], (unsigned long long)T[i].dims[1], (unsigned long long)T[i].dims[2], (unsigned long long)T[i].off, (unsigned long long)T[i].nbytes);
    return 0; }
  if (!strcmp(argv[1], "sanity")) {
    open_all(argv[2]); FILE *o = stdout;
    // S1: bytes read == bytes requested, content equals mmap content
    use_nocache = 1; nthreads = 8; plan_sweep(1u << 20, 256u << 20); Res r = execute(0, 0.2);
    fprintf(o, "S1 bytes=%llu ops=%zu errors=%llu (must be 0)\n", (unsigned long long)r.bytes, r.ops, (unsigned long long)r.errors); free(P.ops);
    // S2: content check: pread vs mmap for 50 random experts' ranges
    int bad = 0; for (int i = 0; i < 50; i++) { Expert *x = &EX[rnd() % ((uint64_t)NL * NE)]; for (int q = 0; q < 3; q++) {
      char *b; posix_memalign((void**)&b, PAGE, (x->len[q] + PAGE - 1) / PAGE * PAGE); ssize_t n = pread(fd_nc, b, x->len[q], x->off[q]);
      if (n != (ssize_t)x->len[q] || memcmp(b, map + x->off[q], x->len[q])) bad++; free(b); } }
    fprintf(o, "S2 content mismatches vs mmap: %d (must be 0)\n", bad);
    // S3: cache defeat. read the same 1 GiB region 3 times with cache ON (no resident filter) => impossible rates
    uint64_t base = data_start + (40ull << 30); size_t n = (1ull << 30) / (1 << 20);
    for (int pass = 0; pass < 3; pass++) {
      use_nocache = 0; nthreads = 16; P.n = n; P.gsize = 0; P.ops = malloc(n * sizeof(Op)); for (size_t i = 0; i < n; i++) P.ops[i] = (Op){base + i * (1u << 20), 1u << 20};
      int res0 = resident(base, 1u << 20); Res q = execute(1e9, 1e9); fprintf(o, "S3 pass %d cache-on same 1GiB: %.2f GB/s  (region resident before: %d, bytes=%llu)\n", pass, q.gbps, res0, (unsigned long long)q.bytes); free(P.ops); }
    // S3b: same region with F_NOCACHE; and mincore check on a never-read region
    use_nocache = 1; P.n = n; P.gsize = 0; P.ops = malloc(n * sizeof(Op)); for (size_t i = 0; i < n; i++) P.ops[i] = (Op){base + i * (1u << 20), 1u << 20};
    Res q = execute(1e9, 1e9); fprintf(o, "S3b F_NOCACHE re-read of the cached region: %.2f GB/s\n", q.gbps); free(P.ops);
    fprintf(o, "S3c mincore: just-read region resident=%d, untouched region (offset 5GiB) resident=%d\n", resident(base, 1u << 20), resident(data_start + (5ull << 30), 1u << 20));
    // S4: evict() must really drop the cache: read region cached, evict, mincore says 0, F_NOCACHE re-read is at SSD speed
    evict(); fprintf(o, "S4 after evict(): previously-cached region resident=%d\n", resident(base, 1u << 20));
    use_nocache = 1; P.n = n; P.gsize = 0; P.ops = malloc(n * sizeof(Op)); for (size_t i = 0; i < n; i++) P.ops[i] = (Op){base + i * (1u << 20), 1u << 20};
    q = execute(1e9, 1e9); fprintf(o, "S4b F_NOCACHE re-read after evict(): %.2f GB/s (SSD speed expected)\n", q.gbps); free(P.ops);
    return 0; }
  if (!strcmp(argv[1], "run")) {
    const char *out = argv[3]; int reps = 3; const char *filter = NULL; double ms = 3, mg = 2; int quick = 0;
    for (int i = 4; i < argc; i++) { if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]); else if (!strcmp(argv[i], "--filter")) filter = argv[++i];
      else if (!strcmp(argv[i], "--min-secs")) ms = atof(argv[++i]); else if (!strcmp(argv[i], "--min-gb")) mg = atof(argv[++i]); else if (!strcmp(argv[i], "--quick")) quick = 1; }
    open_all(argv[2]); FILE *o = fopen(out, "a"); if (ftell(o) == 0) fprintf(o, "workload,N,size,qd,nocache,rep,bytes,secs,gbps,p50us,p99us,ops,rejects,errors\n");
    static Cfg cfgs[400]; int nc_ = 0; static char names[400][64];
    int Ns[4] = {2, 4, 8, 16}; const char *wls[3] = {"today", "sorted", "repack2M"};
    for (int w = 0; w < 3; w++) for (int i = 0; i < 4; i++) cfgs[nc_++] = (Cfg){wls[w], Ns[i], 0, 32};
    uint64_t sizes[6] = {256u << 10, 512u << 10, 1u << 20, 2u << 20, 4u << 20, 8u << 20}; int qds[7] = {1, 2, 4, 8, 16, 32, 64};
    for (int s = 0; s < 6; s++) for (int q = 0; q < 7; q++) cfgs[nc_++] = (Cfg){"sweep", 0, sizes[s], qds[q]};
    for (int i = 0; i < nc_; i++) snprintf(names[i], 64, "%s_N%d_s%llu_q%d", cfgs[i].wl, cfgs[i].N, (unsigned long long)cfgs[i].size, cfgs[i].qd);
    sysinfo("before");
    for (int rep = 1; rep <= reps; rep++) {
      for (int nc = 1; nc >= 0; nc--) for (int i = 0; i < nc_; i++) {
        if (!cfg_wanted(names[i], filter)) continue;
        if (quick && !nc && cfgs[i].size && !(cfgs[i].qd == 16 || cfgs[i].qd == 4)) continue;
        // cache-on subset for the big sweep: sizes 512K/2M/8M x QD 1,4,16,64 (cache-on can only read never-cached pages)
        if (!nc && cfgs[i].size && !((cfgs[i].size == (512u<<10) || cfgs[i].size == (2u<<20) || cfgs[i].size == (8u<<20)) && (cfgs[i].qd == 1 || cfgs[i].qd == 4 || cfgs[i].qd == 16 || cfgs[i].qd == 64))) continue;
        run_cfg(o, cfgs[i], nc, rep, ms, mg);
      }
    }
    sysinfo("after"); fclose(o); return 0; }
  return 2;
}
