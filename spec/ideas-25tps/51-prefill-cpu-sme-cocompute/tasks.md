# tasks — spec/ideas-25tps/51

- [ ] T0 Measurements (R1): sustained ≥30 s concurrent GPU (sg-peak / real q6k prefill kernel loop) + CPU sgemm;
  sgemm at real slice shapes; BNNS/bf16 options (fp32 accumulate only); CPU dequant GB/s per format; MTLSharedEvent
  round-trip latency; SSD read rate while CPU is saturated (spec 49 bench/ssdbench.py). Go/no-go table in notes.
- [ ] T1 CpuDequant: exact fp32 dequant for q8_0, q6_K, q5_K, q4_K, iq4_xs, bf16 from the engine's plane layout
  (read how gguf_repack.metal lays planes out). Test: bitwise vs GPU dequant of the same planes (dump) + fp64 ref;
  sabotage (flip a scale bit) fails.
- [ ] T2 CpuLinear worker: event wait/signal, bf16→fp32 input, sgemm slice, epilogues, bf16 store into the shared
  output columns. Test: vs GPU kernel output at real shapes (max abs/rel error), vs fp64 ref; benchmark throughput
  with dequant overlapped. Sabotage (column offset +1) caught.
- [ ] T3 (after spec 49 T3/T5; coordinator assigns) Prefill-graph integration with SPLASH_PREFILL_CPU_SHARE.
- [ ] T4 End-to-end ABAB: paste pp/s, identity, footprint, tg/s after paste.
