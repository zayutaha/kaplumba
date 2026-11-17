// T19 research: CPU aggregate exact-fp32 math. Threads: S sgemm threads (Accelerate -> SME units), V NEON fma threads.
// usage: cpu-mix <S sgemm threads 0..2> <V neon threads> <seconds>
// VECLIB_MAXIMUM_THREADS must be set by the caller to the S value for a fair SME count.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static atomic_int stop_flag;
static double neon_flops[16];
// NEON: register-blocked fp32 GEMM micro-kernel 8 rows x 12 cols (24 accumulators), panels in L1, sequential k (exact order).
static void *neon_worker(void *arg) {
  long id = (long)arg;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  enum { K = 256 };
  static __thread float A[K * 8], B[K * 12], C[96];
  for (int i = 0; i < K * 8; ++i) A[i] = (float)((i * 7 + id) % 13) * 0.01f;
  for (int i = 0; i < K * 12; ++i) B[i] = (float)((i * 5 + id) % 11) * 0.01f;
  double flops = 0;
  while (!atomic_load_explicit(&stop_flag, memory_order_relaxed)) {
    for (int rep = 0; rep < 64; ++rep) {
      float32x4_t c[8][3];
      for (int r = 0; r < 8; ++r) for (int j = 0; j < 3; ++j) c[r][j] = vdupq_n_f32(0);
      for (int k = 0; k < K; ++k) {
        float32x4_t b0 = vld1q_f32(B + k * 12), b1 = vld1q_f32(B + k * 12 + 4), b2 = vld1q_f32(B + k * 12 + 8);
        float32x4_t a0 = vld1q_f32(A + k * 8), a1 = vld1q_f32(A + k * 8 + 4);
#define ROW(r, av, l) c[r][0] = vfmaq_laneq_f32(c[r][0], b0, av, l); c[r][1] = vfmaq_laneq_f32(c[r][1], b1, av, l); c[r][2] = vfmaq_laneq_f32(c[r][2], b2, av, l);
        ROW(0, a0, 0) ROW(1, a0, 1) ROW(2, a0, 2) ROW(3, a0, 3) ROW(4, a1, 0) ROW(5, a1, 1) ROW(6, a1, 2) ROW(7, a1, 3)
      }
      for (int r = 0; r < 8; ++r) for (int j = 0; j < 3; ++j) vst1q_f32(C + r * 12 + j * 4, c[r][j]);
      flops += 2.0 * 8 * 12 * K;
    }
  }
  neon_flops[id] = flops + C[id % 96] * 0;
  return NULL;
}
static double sme_flops, esme_flops;
static void *sme_worker(void *arg) {
  const int ecore = arg != NULL;
  pthread_set_qos_class_self_np(ecore ? QOS_CLASS_BACKGROUND : QOS_CLASS_USER_INTERACTIVE, 0);
  const int M = 2048, N = 2560, K = 6144;
  float *a = malloc(sizeof(float) * M * K), *b = malloc(sizeof(float) * N * K), *c = malloc(sizeof(float) * M * N);
  for (long i = 0; i < (long)M * K; ++i) a[i] = (float)(i % 17) * 0.01f;
  for (long i = 0; i < (long)N * K; ++i) b[i] = (float)(i % 19) * 0.01f;
  double f = 0;
  while (!atomic_load_explicit(&stop_flag, memory_order_relaxed)) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.f, a, K, b, K, 0.f, c, N);
    f += 2.0 * M * N * K;
  }
  if (ecore) esme_flops = f; else sme_flops = f;
  return NULL;
}
int main(int argc, char **argv) {
  int S = atoi(argv[1]), V = atoi(argv[2]); double secs = atof(argv[3]); int E = argc > 4 ? atoi(argv[4]) : 0;
  pthread_t ts, te, tv[16];
  double t0 = now();
  if (S) pthread_create(&ts, NULL, sme_worker, NULL);
  if (E) pthread_create(&te, NULL, sme_worker, (void *)1);
  for (long i = 0; i < V; ++i) pthread_create(&tv[i], NULL, neon_worker, (void *)i);
  struct timespec d = {(time_t)secs, (long)((secs - (time_t)secs) * 1e9)}; nanosleep(&d, NULL);
  atomic_store(&stop_flag, 1);
  if (S) pthread_join(ts, NULL);
  if (E) pthread_join(te, NULL);
  for (int i = 0; i < V; ++i) pthread_join(tv[i], NULL);
  double el = now() - t0, nf = 0;
  for (int i = 0; i < V; ++i) nf += neon_flops[i];
  printf("cpu-mix sgemm_threads=%d neon_threads=%d %.1fs: SME %.2f TFLOPS, NEON %.2f TFLOPS (%.0f GFLOPS/thread), E-SME %.2f, total %.2f\n", S, V, el,
         sme_flops / el / 1e12, nf / el / 1e12, V ? nf / el / 1e9 / V : 0, esme_flops / el / 1e12, (sme_flops + nf + esme_flops) / el / 1e12);
  return 0;
}
