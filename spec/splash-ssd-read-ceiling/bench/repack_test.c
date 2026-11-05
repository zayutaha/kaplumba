// repack_test: build small fresh copies of a layer subset of the IQ3_S GGUF in two layouts and replay
// real miss sets (sets.txt: "cycle layer e1 e2 ...") against them.  Single C file, no model load.
// build:  clang -O2 -Wall -o repack_test repack_test.c -lpthread
//   repack_test build  <shard1.gguf> <outdir> <layers csv>    writes orig_layout.bin, repacked.bin + tables, fsync
//   repack_test verify <shard1.gguf> <outdir> <layers csv>    byte-compares every expert's 3 ranges in both files vs shard
//   repack_test frag   <file>                                  F_LOG2PHYS_EXT extent walk over the whole file
//   repack_test replay <file> <A|B> <table> <sets> <layers csv> <window 1..4> <label> <out.csv>
//        A: 3 reads/expert (table lines "l kind block_off per"), B: 1 read/expert (table lines "l e off len0 len1 len2")
//   repack_test rand   <file> <size> <threads> <total_bytes> <label> <out.csv>   random aligned reads (Phase-0 style)
//   repack_test sweep  <file> <A|B> <table> <layers csv> <k experts/unit> <qd units in flight> <label> <out.csv>  (>=2 GB and >=3 s, random units)
// Layouts: orig_layout.bin = the 3 tensor blocks of each selected layer verbatim, in source-offset order, each
// block starting at (16 KiB boundary + src_off mod 16 KiB); repacked.bin = per (layer,expert) gate|up|down contiguous,
// each expert starting on a 16 KiB boundary, natural expert order (layer-major).
// A_frag arm = the original shard with table frag_table.txt (source offsets).
#define _DARWIN_C_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mach/mach_time.h>

#define AL 16384ull
#define NE 512
#define MAXL 128
static uint64_t now_ns(void) { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return mach_absolute_time() * tb.numer / tb.denom; }
static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }
static uint64_t rng_s = 0x2545F4914F6CDD1Dull;
static uint64_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }
static uint64_t up(uint64_t x) { return (x + AL - 1) / AL * AL; }

// ---------------- GGUF header (expert tensors) ----------------
typedef struct { uint8_t *b; size_t p; } Cur;
static uint64_t rdn(Cur *c, int n) { uint64_t v = 0; memcpy(&v, c->b + c->p, n); c->p += n; return v; }
static void skip_val(Cur *c, uint32_t t) {
  static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
  if (t == 8) { uint64_t l = rdn(c, 8); c->p += l; }
  else if (t == 9) { uint32_t et = rdn(c, 4); uint64_t n = rdn(c, 8); for (uint64_t i = 0; i < n; i++) skip_val(c, et); }
  else c->p += sz[t];
}
static uint64_t type_bytes(uint32_t t, uint64_t ne) {
  static const struct { int id, be, by; } tb[] = {{0,1,4},{1,1,2},{2,32,18},{3,32,20},{6,32,22},{7,32,24},{8,32,34},
    {10,256,84},{11,256,110},{12,256,144},{13,256,176},{14,256,210},{15,256,292},{16,256,66},{17,256,74},{18,256,98},
    {19,256,50},{20,32,18},{21,256,110},{22,256,82},{23,256,136},{28,1,8},{29,256,56},{30,1,2}};
  for (unsigned i = 0; i < sizeof tb / sizeof *tb; i++) if (tb[i].id == (int)t) return ne / tb[i].be * tb[i].by;
  return 0;
}
static uint64_t BOFF[MAXL][3], BTOT[MAXL][3]; static uint32_t BTYPE[MAXL][3]; static int found[MAXL][3]; static int NL;
static uint64_t fsz;
static void parse_shard(const char *path) {
  int fd = open(path, O_RDONLY); if (fd < 0) die("open shard");
  fcntl(fd, F_NOCACHE, 1);
  struct stat st; fstat(fd, &st); fsz = st.st_size;
  size_t cap = 64u << 20; if (cap > fsz) cap = fsz;
  uint8_t *h = malloc(cap); if (pread(fd, h, cap, 0) != (ssize_t)cap) die("header pread"); close(fd);
  if (memcmp(h, "GGUF", 4)) die("not gguf");
  Cur c = {h, 4}; rdn(&c, 4); uint64_t NT = rdn(&c, 8), nkv = rdn(&c, 8), align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    uint64_t kl = rdn(&c, 8); char key[256] = {0}; memcpy(key, h + c.p, kl < 255 ? kl : 255); c.p += kl;
    uint32_t t = rdn(&c, 4);
    if (!strcmp(key, "general.alignment") && t == 4) { align = rdn(&c, 4); continue; }
    skip_val(&c, t);
  }
  typedef struct { char name[160]; uint32_t type, nd; uint64_t dims[4], off; } T;
  T *Tn = calloc(NT, sizeof *Tn);
  for (uint64_t i = 0; i < NT; i++) {
    uint64_t l = rdn(&c, 8); memcpy(Tn[i].name, h + c.p, l < 159 ? l : 159); c.p += l;
    Tn[i].nd = rdn(&c, 4); for (uint32_t d = 0; d < Tn[i].nd; d++) Tn[i].dims[d] = rdn(&c, 8);
    Tn[i].type = rdn(&c, 4); Tn[i].off = rdn(&c, 8);
  }
  uint64_t ds = (c.p + align - 1) / align * align;
  for (uint64_t i = 0; i < NT; i++) {
    int l; char k[64];
    if (sscanf(Tn[i].name, "blk.%d.%63s", &l, k) != 2) continue;
    int kind = !strcmp(k, "ffn_gate_exps.weight") ? 0 : !strcmp(k, "ffn_up_exps.weight") ? 1 : !strcmp(k, "ffn_down_exps.weight") ? 2 : -1;
    if (kind < 0) continue;
    if (l < 0 || l >= MAXL) die("layer range");
    if (Tn[i].nd < 3 || Tn[i].dims[2] != NE) die("dim[2] != 512");
    uint64_t ne = 1; for (uint32_t d = 0; d < Tn[i].nd; d++) ne *= Tn[i].dims[d];
    uint64_t nb = type_bytes(Tn[i].type, ne);
    if (!nb) { uint64_t next = fsz - ds; for (uint64_t j = 0; j < NT; j++) if (Tn[j].off > Tn[i].off && Tn[j].off < next) next = Tn[j].off; nb = next - Tn[i].off; }
    if (nb % NE) die("tensor bytes not divisible by 512");
    if (found[l][kind]++) die("dup");
    BOFF[l][kind] = ds + Tn[i].off; BTOT[l][kind] = nb; BTYPE[l][kind] = Tn[i].type;
    if (BOFF[l][kind] + nb > fsz) die("expert tensor beyond shard 1 (lives in shard 2?)");
  }
  NL = 0; for (int l = 0; l < MAXL; l++) for (int k = 0; k < 3; k++) if (found[l][k]) NL = l + 1;
  free(Tn); free(h);
}
static int parse_layers(const char *s, int *out) {
  int n = 0; char *d = strdup(s), *tok = strtok(d, ",");
  while (tok) { int l = atoi(tok); if (l < 0 || l >= NL || n >= MAXL) die("bad layer"); for (int k = 0; k < 3; k++) if (found[l][k] != 1) die("layer lacks expert tensors in shard 1"); out[n++] = l; tok = strtok(NULL, ","); }
  free(d); return n;
}
static void pread_all(int fd, void *buf, uint64_t len, uint64_t off) {
  uint64_t got = 0; while (got < len) { uint64_t c = len - got; if (c > (8u << 20)) c = 8u << 20; ssize_t r = pread(fd, (char *)buf + got, c, off + got); if (r <= 0) die("pread short"); got += r; }
}
static void write_all(int fd, const void *buf, uint64_t len) {
  uint64_t put = 0; while (put < len) { uint64_t c = len - put; if (c > (8u << 20)) c = 8u << 20; ssize_t r = write(fd, (const char *)buf + put, c); if (r <= 0) die("write failed"); put += r; }
}
static void *abuf(uint64_t n) { void *p; if (posix_memalign(&p, AL, n + AL)) die("alloc"); return p; }

// ---------------- build ----------------
static void cmd_build(const char *shard, const char *outdir, const char *layers) {
  parse_shard(shard); int L[MAXL]; int nl = parse_layers(layers, L);
  char p1[1024], p2[1024], t1[1024], t2[1024], t3[1024];
  snprintf(p1, sizeof p1, "%s/orig_layout.bin", outdir); snprintf(p2, sizeof p2, "%s/repacked.bin", outdir);
  snprintf(t1, sizeof t1, "%s/orig_table.txt", outdir); snprintf(t2, sizeof t2, "%s/repack_table.txt", outdir); snprintf(t3, sizeof t3, "%s/frag_table.txt", outdir);
  int sfd = open(shard, O_RDONLY); fcntl(sfd, F_NOCACHE, 1);
  int f1 = open(p1, O_CREAT | O_TRUNC | O_WRONLY, 0644), f2 = open(p2, O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (f1 < 0 || f2 < 0) die("create outputs");
  fcntl(f1, F_NOCACHE, 1); fcntl(f2, F_NOCACHE, 1);
  FILE *T1 = fopen(t1, "w"), *T2 = fopen(t2, "w"), *T3 = fopen(t3, "w");
  uint64_t cur1 = 0, cur2 = 0, src_bytes = 0; uint64_t t0 = now_ns();
  static char zero[AL];
  for (int li = 0; li < nl; li++) {
    int l = L[li]; char *blk[3]; int order[3] = {0, 1, 2};
    for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++) if (BOFF[l][order[b]] < BOFF[l][order[a]]) { int x = order[a]; order[a] = order[b]; order[b] = x; }
    for (int k = 0; k < 3; k++) { blk[k] = abuf(BTOT[l][k]); pread_all(sfd, blk[k], BTOT[l][k], BOFF[l][k]); src_bytes += BTOT[l][k]; }
    // (a) verbatim blocks in source order
    for (int oi = 0; oi < 3; oi++) { int k = order[oi];
      uint64_t dst = up(cur1) + BOFF[l][k] % AL;
      if (dst > cur1) write_all(f1, zero, dst - cur1);   // explicit padding, no holes
      write_all(f1, blk[k], BTOT[l][k]); cur1 = dst + BTOT[l][k];
      fprintf(T1, "%d %d %llu %llu\n", l, k, (unsigned long long)dst, (unsigned long long)(BTOT[l][k] / NE));
      fprintf(T3, "%d %d %llu %llu\n", l, k, (unsigned long long)BOFF[l][k], (unsigned long long)(BTOT[l][k] / NE)); }
    // (b) per-expert gate|up|down, 16 KiB-aligned starts
    uint64_t stride = 0; { uint64_t t = 0; for (int k = 0; k < 3; k++) t += BTOT[l][k] / NE; stride = up(t); }
    uint64_t start = up(cur2); if (start > cur2) write_all(f2, zero, start - cur2);
    char *stage = abuf(stride * NE); memset(stage, 0, stride * NE);
    for (int e = 0; e < NE; e++) {
      uint64_t o = (uint64_t)e * stride, ln[3];
      for (int k = 0; k < 3; k++) { ln[k] = BTOT[l][k] / NE; memcpy(stage + o, blk[k] + (uint64_t)e * ln[k], ln[k]); o += ln[k]; }
      fprintf(T2, "%d %d %llu %llu %llu %llu\n", l, e, (unsigned long long)(start + (uint64_t)e * stride), (unsigned long long)ln[0], (unsigned long long)ln[1], (unsigned long long)ln[2]);
    }
    write_all(f2, stage, stride * NE); cur2 = start + stride * NE;
    fprintf(stderr, "layer %2d: types g/u/d=%u/%u/%u per-expert=%llu/%llu/%llu stride=%llu  orig_size=%.2f GB repack_size=%.2f GB (%.1fs)\n", l,
      BTYPE[l][0], BTYPE[l][1], BTYPE[l][2], (unsigned long long)(BTOT[l][0] / NE), (unsigned long long)(BTOT[l][1] / NE), (unsigned long long)(BTOT[l][2] / NE),
      (unsigned long long)stride, cur1 / 1e9, cur2 / 1e9, (now_ns() - t0) / 1e9);
    for (int k = 0; k < 3; k++) free(blk[k]); free(stage);
  }
  fclose(T1); fclose(T2); fclose(T3);
  uint64_t tw = now_ns();
  if (fsync(f1) || fsync(f2)) die("fsync"); fcntl(f1, F_FULLFSYNC); fcntl(f2, F_FULLFSYNC);
  close(f1); close(f2);
  fprintf(stderr, "DONE source_bytes=%llu orig=%llu repacked=%llu fsync=%.2fs total=%.1fs\n", (unsigned long long)src_bytes, (unsigned long long)cur1, (unsigned long long)cur2, (now_ns() - tw) / 1e9, (now_ns() - t0) / 1e9);
}

// ---------------- verify (full byte compare) ----------------
static void cmd_verify(const char *shard, const char *outdir, const char *layers) {
  parse_shard(shard); int L[MAXL]; int nl = parse_layers(layers, L);
  char p1[1024], p2[1024], t1[1024], t2[1024];
  snprintf(p1, sizeof p1, "%s/orig_layout.bin", outdir); snprintf(p2, sizeof p2, "%s/repacked.bin", outdir);
  snprintf(t1, sizeof t1, "%s/orig_table.txt", outdir); snprintf(t2, sizeof t2, "%s/repack_table.txt", outdir);
  int sfd = open(shard, O_RDONLY), f1 = open(p1, O_RDONLY), f2 = open(p2, O_RDONLY); fcntl(sfd, F_NOCACHE, 1); fcntl(f1, F_NOCACHE, 1); fcntl(f2, F_NOCACHE, 1);
  FILE *T1 = fopen(t1, "r"), *T2 = fopen(t2, "r"); if (!T1 || !T2) die("tables");
  uint64_t bad_blocks = 0, bad_experts = 0, cmp_bytes = 0, experts = 0; int l, k, e;
  unsigned long long off, per;
  uint64_t o1[MAXL][3], pe[MAXL][3]; memset(o1, 0, sizeof o1);
  while (fscanf(T1, "%d %d %llu %llu", &l, &k, &off, &per) == 4) { o1[l][k] = off; pe[l][k] = per; }
  for (int li = 0; li < nl; li++) {
    int ly = L[li]; char *S[3], *O[3];
    for (int kk = 0; kk < 3; kk++) { uint64_t n = BTOT[ly][kk]; if (pe[ly][kk] * NE != n) die("table per mismatch");
      S[kk] = abuf(n); O[kk] = abuf(n); pread_all(sfd, S[kk], n, BOFF[ly][kk]); pread_all(f1, O[kk], n, o1[ly][kk]);
      if (memcmp(S[kk], O[kk], n)) { bad_blocks++; fprintf(stderr, "MISMATCH orig block layer %d kind %d\n", ly, kk); } cmp_bytes += n; }
    uint64_t first = 0, last = 0, lastlen = 0; static unsigned long long eo[NE], el[NE][3];
    for (int ee = 0; ee < NE; ee++) { if (fscanf(T2, "%d %d %llu %llu %llu %llu", &l, &e, &eo[ee], &el[ee][0], &el[ee][1], &el[ee][2]) != 6 || l != ly || e != ee) die("repack table order"); }
    first = eo[0]; last = eo[NE - 1]; lastlen = el[NE - 1][0] + el[NE - 1][1] + el[NE - 1][2];
    char *R = abuf(last + lastlen - first); pread_all(f2, R, last + lastlen - first, first);
    for (int ee = 0; ee < NE; ee++) { uint64_t o = eo[ee] - first; int bad = 0;
      for (int kk = 0; kk < 3; kk++) { if (el[ee][kk] != pe[ly][kk]) die("len mismatch");
        if (memcmp(R + o, S[kk] + (uint64_t)ee * el[ee][kk], el[ee][kk])) bad = 1; o += el[ee][kk]; cmp_bytes += el[ee][kk]; }
      experts++; if (bad) { bad_experts++; fprintf(stderr, "MISMATCH repacked layer %d expert %d\n", ly, ee); } }
    for (int kk = 0; kk < 3; kk++) { free(S[kk]); free(O[kk]); } free(R);
  }
  printf("verify: layers=%d experts=%llu compared_bytes=%llu bad_orig_blocks=%llu bad_repacked_experts=%llu => %s\n", nl,
         (unsigned long long)experts, (unsigned long long)cmp_bytes, (unsigned long long)bad_blocks, (unsigned long long)bad_experts, (bad_blocks || bad_experts) ? "FAIL" : "PASS");
  exit(bad_blocks || bad_experts);
}

// ---------------- frag ----------------
static int cmpu(const void *a, const void *b) { uint64_t x = *(uint64_t *)a, y = *(uint64_t *)b; return x < y ? -1 : x > y; }
static void cmd_frag(const char *path) {
  int fd = open(path, O_RDONLY); struct stat st; fstat(fd, &st); uint64_t n = 0, cap = 1 << 16, p = 0, sz = st.st_size, sumlen = 0;
  uint64_t *ext = malloc(cap * 8); uint64_t winp = 0, wins = 0;
  uint64_t win_end = 1ull << 30, win_ext = 0; double minwin = 1e18, maxwin = 0;
  while (p < sz) {
    struct log2phys l; memset(&l, 0, sizeof l); l.l2p_devoffset = p; l.l2p_contigbytes = sz - p;
    if (fcntl(fd, F_LOG2PHYS_EXT, &l) || l.l2p_contigbytes <= 0) { fprintf(stderr, "l2p failed at %llu\n", (unsigned long long)p); break; }
    uint64_t c = l.l2p_contigbytes; if (p + c > sz) c = sz - p;
    if (n == cap) { cap *= 2; ext = realloc(ext, cap * 8); } ext[n++] = c; sumlen += c;
    p += c; (void)winp;
  }
  // per-1GiB-window extent counts (an extent counts toward the window where it starts)
  p = 0; uint64_t i = 0; win_ext = 0; win_end = 1ull << 30;
  for (i = 0; i < n; i++) { while (p >= win_end) { double e = win_ext; if (e < minwin) minwin = e; if (e > maxwin) maxwin = e; wins++; win_ext = 0; win_end += 1ull << 30; } win_ext++; p += ext[i]; }
  uint64_t mn = ext[0], mx = ext[0]; for (i = 0; i < n; i++) { if (ext[i] < mn) mn = ext[i]; if (ext[i] > mx) mx = ext[i]; }
  qsort(ext, n, 8, cmpu);
  // byte-weighted median: extent size such that half of the bytes sit in larger extents
  uint64_t acc = 0, wm = 0; for (i = 0; i < n; i++) { acc += ext[i]; if (acc * 2 >= sumlen) { wm = ext[i]; break; } }
  printf("%s: size=%.2f GB extents=%llu avg=%.2f MiB min=%.3f MiB median(count)=%.2f MiB byte-weighted-median=%.2f MiB max=%.1f MiB; full 1GiB windows=%llu extents/window min=%.0f max=%.0f\n",
         path, sz / 1e9, (unsigned long long)n, sz / 1048576.0 / n, mn / 1048576.0, ext[n / 2] / 1048576.0, wm / 1048576.0, mx / 1048576.0, (unsigned long long)wins, wins ? minwin : 0, maxwin);
  uint64_t lt1m = 0; for (i = 0; i < n; i++) if (ext[i] < (1u << 20)) lt1m++;
  printf("  extents < 1 MiB: %llu (%.2f%%)\n", (unsigned long long)lt1m, 100.0 * lt1m / n);
}

// ---------------- replay ----------------
typedef struct { uint64_t off, len; uint32_t set; } Op;
static Op *ops; static size_t nops; static uint64_t max_op_len; static int rfd;
static int nsets, *set_layer, *set_nexp, *set_first; static uint16_t *set_exp; static size_t nexp_total;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv_work = PTHREAD_COND_INITIALIZER, cv_main = PTHREAD_COND_INITIALIZER;
static size_t q_head, q_tail; static int inflight, completed, quit_flag; static uint64_t bytes_req_tot, bytes_done_tot, mismatch_ops;
static uint32_t *set_remaining; static uint64_t *t_submit, *t_done;
#define NTHREADS 32
static void *worker(void *arg) {
  (void)arg; void *buf = abuf(max_op_len);
  for (;;) {
    pthread_mutex_lock(&mu); while (!quit_flag && q_head == q_tail) pthread_cond_wait(&cv_work, &mu);
    if (q_head == q_tail && quit_flag) { pthread_mutex_unlock(&mu); break; }
    size_t i = q_head++; pthread_mutex_unlock(&mu);
    Op o = ops[i]; uint64_t got = 0, want = o.len;
#ifdef SABOTAGE_SHORT
    if (want > AL) want -= AL;
#endif
    while (got < want) { ssize_t r = pread(rfd, (char *)buf + got, want - got, o.off + got); if (r <= 0) break; got += r; }
    pthread_mutex_lock(&mu); bytes_req_tot += o.len; bytes_done_tot += got; if (got != o.len) mismatch_ops++;
    if (--set_remaining[o.set] == 0) { t_done[o.set] = now_ns(); inflight--; completed++; pthread_cond_signal(&cv_main); }
    pthread_mutex_unlock(&mu);
  }
  free(buf); return NULL;
}
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }
static void cmd_replay(int argc, char **argv) {
  if (argc != 10) die("replay usage");
  const char *path = argv[2]; char arm = argv[3][0]; const char *tab = argv[4], *setf = argv[5], *layers = argv[6]; int window = atoi(argv[7]); const char *label = argv[8], *outp = argv[9];
  if ((arm != 'A' && arm != 'B') || window < 1 || window > 4) die("arm/window");
  static uint64_t A[MAXL][3], APER[MAXL][3], BO[MAXL][NE], BL[MAXL][NE][3]; static int inlayer[MAXL], haveA[MAXL][3], haveB[MAXL][NE];
  { char *d = strdup(layers), *tok = strtok(d, ","); while (tok) { inlayer[atoi(tok)] = 1; tok = strtok(NULL, ","); } free(d); }
  FILE *T = fopen(tab, "r"); if (!T) die("table");
  if (arm == 'A') { int l, k; unsigned long long off, per; while (fscanf(T, "%d %d %llu %llu", &l, &k, &off, &per) == 4) { A[l][k] = off; APER[l][k] = per; haveA[l][k] = 1; } }
  else { int l, e; unsigned long long off, a, b, c; while (fscanf(T, "%d %d %llu %llu %llu %llu", &l, &e, &off, &a, &b, &c) == 6) { BO[l][e] = off; BL[l][e][0] = a; BL[l][e][1] = b; BL[l][e][2] = c; haveB[l][e] = 1; } }
  fclose(T);
  // sets filtered to selected layers
  FILE *f = fopen(setf, "r"); if (!f) die("sets"); char *line = NULL; size_t lc = 0; ssize_t n; int capS = 40000;
  set_layer = malloc(capS * 4); set_nexp = malloc(capS * 4); set_first = malloc((capS + 1) * 4); set_exp = malloc((1 << 20) * 2); size_t ne = 0;
  while ((n = getline(&line, &lc, f)) > 0) { char *p = line, *end; strtoll(p, &end, 10); p = end; long layer = strtol(p, &end, 10); p = end;
    if (layer < 0 || layer >= MAXL || !inlayer[layer]) continue; int cnt = 0, first = (int)ne;
    for (;;) { long e = strtol(p, &end, 10); if (end == p) break; p = end; if (e < 0 || e >= NE) continue; int dup = 0; for (int j = first; j < (int)ne; j++) if (set_exp[j] == e) { dup = 1; break; } if (dup) continue; set_exp[ne++] = e; cnt++; }
    if (!cnt) { ne = first; continue; } set_layer[nsets] = layer; set_nexp[nsets] = cnt; set_first[nsets] = first; nsets++; }
  set_first[nsets] = ne; nexp_total = ne; fclose(f);
  ops = malloc(ne * 3 * sizeof(Op)); nops = 0;
  for (int s = 0; s < nsets; s++) for (int j = set_first[s]; j < set_first[s] + set_nexp[s]; j++) { int l = set_layer[s], e = set_exp[j];
    if (arm == 'A') for (int k = 0; k < 3; k++) { if (!haveA[l][k]) die("layer missing in table"); ops[nops++] = (Op){A[l][k] + (uint64_t)e * APER[l][k], APER[l][k], (uint32_t)s}; }
    else { if (!haveB[l][e]) die("expert missing in table"); ops[nops++] = (Op){BO[l][e], BL[l][e][0] + BL[l][e][1] + BL[l][e][2], (uint32_t)s}; } }
  for (size_t i = 0; i < nops; i++) if (ops[i].len > max_op_len) max_op_len = ops[i].len;
  rfd = open(path, O_RDONLY); if (rfd < 0 || fcntl(rfd, F_NOCACHE, 1)) die("open/F_NOCACHE");
  int mfd = open(path, O_RDONLY); struct stat st; fstat(mfd, &st); uint64_t sz = st.st_size;
  for (size_t i = 0; i < nops; i++) if (ops[i].off + ops[i].len > sz) die("op beyond EOF");
  uint8_t *map = mmap(NULL, sz, PROT_READ, MAP_SHARED, mfd, 0); if (map == MAP_FAILED) die("mmap");
  // residency check (mincore) + evict via msync(MS_INVALIDATE) if anything resident
  double res[2] = {0, 0};
  for (int attempt = 0; attempt < 2; attempt++) {
    static char vec[4096]; uint64_t tot = 0, rs = 0;
    for (int i = 0; i < 3000; i++) { Op o = ops[rnd() % nops]; uint64_t a = o.off / AL * AL, b = up(o.off + o.len); if ((b - a) / AL > sizeof vec) die("vec"); if (mincore(map + a, b - a, vec)) die("mincore"); for (size_t k = 0; k < (b - a) / AL; k++) { tot++; rs += vec[k] & 1; } }
    res[attempt] = 100.0 * rs / tot; if (attempt == 0 && res[0] > 0.0) msync(map, sz, MS_INVALIDATE);
    if (attempt == 0 && res[0] == 0.0) { res[1] = 0; break; }
  }
  // run
  set_remaining = calloc(nsets, 4); t_submit = calloc(nsets, 8); t_done = calloc(nsets, 8);
  size_t *opf = malloc((nsets + 1) * sizeof(size_t)); size_t oi = 0; opf[0] = 0; for (int s = 0; s < nsets; s++) { size_t c = 0; while (oi < nops && ops[oi].set == (uint32_t)s) { c++; oi++; } opf[s + 1] = opf[s] + c; }
  pthread_t th[NTHREADS]; for (int i = 0; i < NTHREADS; i++) pthread_create(&th[i], NULL, worker, NULL); usleep(20000);
  uint64_t t0 = now_ns();
  for (int s = 0; s < nsets; s++) { pthread_mutex_lock(&mu); while (inflight >= window) pthread_cond_wait(&cv_main, &mu); inflight++; t_submit[s] = now_ns(); set_remaining[s] = opf[s + 1] - opf[s]; q_tail = opf[s + 1]; pthread_cond_broadcast(&cv_work); pthread_mutex_unlock(&mu); }
  pthread_mutex_lock(&mu); while (completed < nsets) pthread_cond_wait(&cv_main, &mu); uint64_t t1 = now_ns(); quit_flag = 1; pthread_cond_broadcast(&cv_work); pthread_mutex_unlock(&mu);
  for (int i = 0; i < NTHREADS; i++) pthread_join(th[i], NULL);
  double wall = (t1 - t0) / 1e9, gbps = bytes_done_tot / 1e9 / wall; double *lat = malloc(nsets * 8); for (int s = 0; s < nsets; s++) lat[s] = (t_done[s] - t_submit[s]) / 1e6; qsort(lat, nsets, 8, cmpd);
  uint64_t expect = 0; for (size_t i = 0; i < nops; i++) expect += ops[i].len;
  { char vec2[1]; (void)vec2; }
  // residency after
  double after; { static char vec[4096]; uint64_t tot = 0, rs = 0; for (int i = 0; i < 3000; i++) { Op o = ops[rnd() % nops]; uint64_t a = o.off / AL * AL, b = up(o.off + o.len); mincore(map + a, b - a, vec); for (size_t k = 0; k < (b - a) / AL; k++) { tot++; rs += vec[k] & 1; } } after = 100.0 * rs / tot; }
  FILE *out = fopen(outp, "a"); if (ftell(out) == 0) fprintf(out, "label,arm,window,nsets,nexperts,nreads,bytes_req,bytes_done,mismatch_ops,wall_s,gbps,mean_read_B,set_p50_ms,set_p99_ms,resident_before_pct,resident_after_evict_pct,resident_after_run_pct\n");
  fprintf(out, "%s,%c,%d,%d,%zu,%zu,%llu,%llu,%llu,%.3f,%.3f,%.0f,%.2f,%.2f,%.2f,%.2f,%.2f\n", label, arm, window, nsets, nexp_total, nops, (unsigned long long)bytes_req_tot, (unsigned long long)bytes_done_tot, (unsigned long long)mismatch_ops, wall, gbps, (double)expect / nops, lat[nsets / 2], lat[(size_t)(nsets * 0.99)], res[0], res[1], after); fclose(out);
  fprintf(stderr, "%s: %.3f GB/s wall=%.1fs sets=%d reads=%zu req=%.3fGB done=%.3fGB (expect %.3fGB) mismatch=%llu p50=%.2fms p99=%.2fms resident before=%.2f%% after=%.2f%%\n", label, gbps, wall, nsets, nops, bytes_req_tot / 1e9, bytes_done_tot / 1e9, expect / 1e9, (unsigned long long)mismatch_ops, lat[nsets / 2], lat[(size_t)(nsets * 0.99)], res[0], after);
  exit((mismatch_ops || bytes_req_tot != expect || bytes_done_tot != bytes_req_tot) ? 3 : 0);
}

// ---------------- rand ----------------
static uint64_t r_size, r_budget, r_slots; static int r_fd; static volatile uint64_t r_total, r_err;
static void *rworker(void *a) { (void)a; void *b = abuf(r_size); uint64_t s = (uint64_t)pthread_self() * 2654435761ull + 1, done = 0;
  while (done < r_budget) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; uint64_t off = (s % r_slots) * r_size; if (pread(r_fd, b, r_size, off) != (ssize_t)r_size) __sync_fetch_and_add(&r_err, 1); done += r_size; }
  __sync_fetch_and_add(&r_total, done); free(b); return NULL; }
static void cmd_rand(int argc, char **argv) {
  if (argc != 8) die("rand usage"); const char *path = argv[2]; r_size = strtoull(argv[3], 0, 0); int thr = atoi(argv[4]); uint64_t total = strtoull(argv[5], 0, 0); const char *label = argv[6], *outp = argv[7];
  int mfd = open(path, O_RDONLY); struct stat st; fstat(mfd, &st); uint64_t sz = st.st_size; r_slots = sz / r_size; r_budget = total / thr / r_size * r_size;
  uint8_t *map = mmap(NULL, sz, PROT_READ, MAP_SHARED, mfd, 0); msync(map, sz, MS_INVALIDATE);
  char vec[1]; uint64_t rs = 0; for (int i = 0; i < 512; i++) { mincore(map + (rnd() % (sz / AL)) * AL, AL, vec); rs += vec[0] & 1; }
  r_fd = open(path, O_RDONLY); fcntl(r_fd, F_NOCACHE, 1); pthread_t t[128]; uint64_t t0 = now_ns();
  for (int i = 0; i < thr; i++) pthread_create(&t[i], 0, rworker, 0); for (int i = 0; i < thr; i++) pthread_join(t[i], 0);
  double s = (now_ns() - t0) / 1e9; FILE *o = fopen(outp, "a"); if (ftell(o) == 0) fprintf(o, "label,size,threads,bytes,secs,gbps,resident_pct,err\n");
  fprintf(o, "%s,%llu,%d,%llu,%.3f,%.3f,%.2f,%llu\n", label, (unsigned long long)r_size, thr, (unsigned long long)r_total, s, r_total / s / 1e9, 100.0 * rs / 512, (unsigned long long)r_err); fclose(o);
  fprintf(stderr, "%s: size=%llu thr=%d %.3f GB/s (%.1fs, resident %.1f%%, err=%llu)\n", label, (unsigned long long)r_size, thr, r_total / s / 1e9, s, 100.0 * rs / 512, (unsigned long long)r_err);
}


// ---------------- sweep: raw random read sweep, unit = k adjacent experts, qd units in flight ----------------
static uint64_t sw_A[MAXL][3], sw_APER[MAXL][3], sw_BO[MAXL][NE], sw_BT[MAXL][NE]; static int sw_L[MAXL], sw_nl, sw_k; static char sw_arm; static int sw_fd; static uint64_t sw_fsz;
static volatile uint64_t sw_bytes, sw_reads, sw_short; static volatile int sw_stop; static uint64_t sw_t0, sw_minbytes, sw_minns;
typedef struct { int id; } SwW;
static void *sw_worker(void *p) {
  int id = ((SwW *)p)->id; uint64_t s = ((uint64_t)id + 1) * 0x9E3779B97F4A7C15ull ^ now_ns();
  uint64_t maxlen = 0; for (int i = 0; i < sw_nl; i++) { int l = sw_L[i]; for (int e = 0; e < NE; e++) { uint64_t len = sw_arm == 'A' ? sw_k * sw_APER[l][id % 3] : 0; if (len > maxlen) maxlen = len; } }
  if (sw_arm == 'B') maxlen = ((uint64_t)sw_k * 3 << 20) + 2 * AL;
  maxlen += 2 * AL; void *buf = abuf(maxlen);
  for (;;) {
    if (sw_stop) break;
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; int l = sw_L[s % sw_nl]; s ^= s << 13; s ^= s >> 7; s ^= s << 17; int e = s % (NE - sw_k + 1);
    uint64_t off, len;
    if (sw_arm == 'A') { int kind = id % 3; off = sw_A[l][kind] + (uint64_t)e * sw_APER[l][kind]; len = (uint64_t)sw_k * sw_APER[l][kind]; }
    else { off = sw_BO[l][e]; len = sw_BO[l][e + sw_k - 1] + sw_BT[l][e + sw_k - 1] - off; }
    // unaligned F_NOCACHE reads were measured to leave 25-75% of the file resident (A, k>=2) => read the 16 KiB-aligned superset
    uint64_t a0 = off / AL * AL, a1 = up(off + len); if (a1 > sw_fsz) a1 = sw_fsz; uint64_t rl = a1 - a0;
    uint64_t got = 0; while (got < rl) { ssize_t r = pread(sw_fd, (char *)buf + got, rl - got, a0 + got); if (r <= 0) break; got += r; }
    __sync_fetch_and_add(&sw_bytes, got >= rl ? len : 0); __sync_fetch_and_add(&sw_reads, 1); if (got != rl) __sync_fetch_and_add(&sw_short, 1);
    if (sw_bytes >= sw_minbytes && now_ns() - sw_t0 >= sw_minns) sw_stop = 1;
  }
  free(buf); return NULL;
}
static void cmd_sweep(int argc, char **argv) {
  if (argc != 10) die("sweep usage: sweep <file> <A|B> <table> <layers> <k> <qd> <label> <out.csv>");
  const char *path = argv[2]; sw_arm = argv[3][0]; const char *tab = argv[4], *layers = argv[5]; sw_k = atoi(argv[6]); int qd = atoi(argv[7]); const char *label = argv[8], *outp = argv[9];
  if ((sw_arm != 'A' && sw_arm != 'B') || sw_k < 1 || sw_k > 16 || qd < 1 || qd > 16) die("sweep args");
  { char *d = strdup(layers), *tok = strtok(d, ","); while (tok) { sw_L[sw_nl++] = atoi(tok); tok = strtok(NULL, ","); } free(d); }
  FILE *T = fopen(tab, "r"); if (!T) die("table");
  if (sw_arm == 'A') { int l, k; unsigned long long off, per; while (fscanf(T, "%d %d %llu %llu", &l, &k, &off, &per) == 4) { sw_A[l][k] = off; sw_APER[l][k] = per; } }
  else { int l, e; unsigned long long off, a, b, c; while (fscanf(T, "%d %d %llu %llu %llu %llu", &l, &e, &off, &a, &b, &c) == 6) { sw_BO[l][e] = off; sw_BT[l][e] = a + b + c; } }
  fclose(T);
  int mfd = open(path, O_RDONLY); struct stat st; fstat(mfd, &st); uint64_t sz = st.st_size; uint8_t *map = mmap(NULL, sz, PROT_READ, MAP_SHARED, mfd, 0); if (map == MAP_FAILED) die("mmap");  sw_fsz = sz;
  double res0 = 0; { char vec[1]; uint64_t rs = 0; for (int i = 0; i < 4000; i++) { mincore(map + (rnd() % (sz / AL)) * AL, AL, vec); rs += vec[0] & 1; } res0 = 100.0 * rs / 4000; }
  if (res0 > 0) msync(map, sz, MS_INVALIDATE);
  double res1 = 0; { char vec[1]; uint64_t rs = 0; for (int i = 0; i < 4000; i++) { mincore(map + (rnd() % (sz / AL)) * AL, AL, vec); rs += vec[0] & 1; } res1 = 100.0 * rs / 4000; }
  sw_fd = open(path, O_RDONLY); if (sw_fd < 0 || fcntl(sw_fd, F_NOCACHE, 1)) die("open/nocache");
  sw_minbytes = 2ull << 30; sw_minns = 3000000000ull; int nthr = sw_arm == 'A' ? qd * 3 : qd;
  pthread_t th[64]; SwW w[64]; sw_t0 = now_ns();
  for (int i = 0; i < nthr; i++) { w[i].id = i; pthread_create(&th[i], 0, sw_worker, &w[i]); }
  for (int i = 0; i < nthr; i++) pthread_join(th[i], 0);
  double secs = (now_ns() - sw_t0) / 1e9, gbps = sw_bytes / secs / 1e9;
  double res2; { char vec[1]; uint64_t rs = 0; for (int i = 0; i < 4000; i++) { mincore(map + (rnd() % (sz / AL)) * AL, AL, vec); rs += vec[0] & 1; } res2 = 100.0 * rs / 4000; }
  FILE *o = fopen(outp, "a"); if (ftell(o) == 0) fprintf(o, "label,arm,k,qd,threads,reads,bytes,short_reads,secs,gbps,res_before,res_after_evict,res_after_run\n");
  fprintf(o, "%s,%c,%d,%d,%d,%llu,%llu,%llu,%.3f,%.3f,%.2f,%.2f,%.2f\n", label, sw_arm, sw_k, qd, nthr, (unsigned long long)sw_reads, (unsigned long long)sw_bytes, (unsigned long long)sw_short, secs, gbps, res0, res1, res2); fclose(o);
  fprintf(stderr, "%s arm=%c k=%d qd=%d: %.3f GB/s (%.1fs, %.2f GB, short=%llu, res %.2f/%.2f/%.2f)\n", label, sw_arm, sw_k, qd, gbps, secs, sw_bytes / 1e9, (unsigned long long)sw_short, res0, res1, res2);
  exit(sw_short || res1 > 1.0 || res2 > 1.0 ? 3 : 0);
}

int main(int argc, char **argv) {
  if (argc < 3) die("usage: see header");
  if (!strcmp(argv[1], "build") && argc == 5) cmd_build(argv[2], argv[3], argv[4]);
  else if (!strcmp(argv[1], "verify") && argc == 5) cmd_verify(argv[2], argv[3], argv[4]);
  else if (!strcmp(argv[1], "frag") && argc == 3) cmd_frag(argv[2]);
  else if (!strcmp(argv[1], "replay")) cmd_replay(argc, argv);
  else if (!strcmp(argv[1], "rand")) cmd_rand(argc, argv);
  else if (!strcmp(argv[1], "sweep")) cmd_sweep(argc, argv);
  else die("usage: see header");
  return 0;
}
