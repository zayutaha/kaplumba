# L28 / archaeologist — CPU P-cores as a second compute engine (wt-59-t4i source)

Read-only. No model loaded, no build, no files changed except this report. Engine tree = shipped binary's tree
(`FACTS.md:11`). Numbers are MEASURED (cited), DERIVED (my arithmetic on cited numbers) or GUESS (labelled).

## Bottom line

**Zero surviving L28 ideas as a path to 24.4 tok/s. One important half-built artifact found:** a *bitwise-proven*
CPU-SME matmul (`CpuMatmul`, `SPLASH_PREFILL_CPU_SPLIT=1`) was built, accepted at 15 GB for **prefill** and never
merged into the shipped tree. Its planned decode extension — "CPU share of expert tiles" (T19e/T21c) — is still
open, unbuilt. This changes one thing the other three L28 stances assert: cross-ISA bitwise identity has actually
been *demonstrated* here (identity md5 x3 = reference, 0 mismatches), not merely hoped for. What is unproven is the
specific MoE dequant path (5 of 6 expert formats are outside the proven set).

Everything else CPU-shaped in the shipped tree is load-time work, one bookkeeping thread, or a flag already killed.
No flag-gated CPU *compute* mechanism exists in `wt-59-t4i` that could be switched on at 10.7 GB.

## Archaeology disposition — what is in the source, and what it does at 10.7 GB

| mechanism | source / flag | default → shipped | tuned for | 10.7 GB consequence | verdict |
|---|---|---|---|---|---|
| `parallelFor` / `loadThreads()` — CPU workers on `hardware_concurrency()` (all cores) via `DISPATCH_APPLY_AUTO` | `WeightImages.cpp:70-88` | always on, load only | weight-image build time | callers are `GgufPreparation.cpp:509,652` and `VisionPreparation.cpp:108` — **all load-time**. Zero decode call sites (grep this session) | **NO DECODE HOOK**; reusing it for arrival matvec is greenfield, and it would need QoS capping: readers are `QOS_CLASS_USER_INTERACTIVE` (`SsdReaders.cpp:523`) |
| CPU GGUF conversion at image write | `GgufPreparation.cpp:619-652` (`writeGgufImage`) | on for copies the CPU converts; GPU decodes the rest via `writeDecoded` | load | same — no per-cycle work; six expert formats never converted here | **LOAD ONLY** |
| `HostStepRunner` — one `std::thread`, `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)`, 5 ms spin | `MetalBackend.mm:677-798` (QoS at `:737`, spin at `:716,723-733`) | always on | comment claims +4% at **M5 Max, 16 GB experts**, pickup 26 vs 70 µs (`:677-684`) | at 10.7 GB it runs read-completion/lease bookkeeping, **no FP math**; 15–40 µs pickup is irrelevant next to a 140 ms read term (`FACTS.md:131-133`) | shipped; no compute to reclaim |
| GPU-awake spin flag | `ExpertExecution.hpp:11-21`, wired at `ExpertStore.cpp:4079-4081` | default `awake`, unset in `splash-chat` | comment at `ExpertStore.cpp:4077-4078`: decode loads "come about every millisecond and most end within one" — a fast-read/15 GB premise | `idle` alternative is **KILLED** (awake 14.74 vs idle 13.61 tok/s, `w0-F8e-c.md:171`; spin removal ~0 ms, `w0-F8a-a.md:80`) | **DEAD** |
| `SPLASH_EXPERT_EXECUTION` = `full`/`serial`/`overlap` | `ExpertExecution.hpp:36-53`; shipped `overlap` (`splash-chat:26`) | code default `full`; shipped override `overlap` | resident-split overlap tuned for streamed reads | `ResidentSplitOverlap` (`ExpertStore.cpp:4093-4117`) already computes resident experts on the **GPU** in the deferred host window; all three modes are GPU math + CPU bookkeeping | no CPU math in any mode |
| `moe_expert_load` → `gguf_repack_group` | `ops/MoE.cpp:704-710`, `gguf_repack.metal:224-240` (transform `:38-209`) | always on, ~2.59 ms/cycle @15 GB (`FACTS.md:43`) | 15 GB ledger; no 10.7 GB bucket exists (`FACTS.md:48`) | pure **integer** bit-repack (sign/grid/ninth-bit/scale), no floating point — CPU-portable with a byte-compare proof. Scaling by staged bytes gives ≈5.27 ms/cycle @10.7 GB (DERIVED, `w1-L23-phys.md:15`) | bit-exact-able but ≤+0.4 tok/s; "persistent repack" is KILL/PARTIAL (`w0-F8c-b.md:73`; `EXTREME_LOG.md:70-71`), and L23/L25 offline pre-conversion dominates it |
| `ExpertReadSchedule` — CPU-only policy queue | `ExpertReadSchedule.hpp:23-26`; only caller is `dev/tests/engine/expert_read_schedule_test.cpp`; note `implementation_notes.read-scheduler.md:5-6`: "no I/O or runtime call sites" | never wired | "future read pipeline" from 15 GB spec | its policy now lives in `SsdReaders` (`w1-L19-arch.md:15`); reviving it changes no bytes and no order | **DEAD SCAFFOLDING** (already catalogued by L19) |
| `ColdScorePredictor` / `ExpertCandidateSelector` — CPU-side decision routines | `ExpertStore.cpp:2514-2570,3836-3856`; requires `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` (`ColdScorePredictor.cpp:167-171`) | flag-gated **off** in `splash-chat` | 15 GB read-ahead work | live kill at this config: pred-on 9.4 vs off 9.8 tok/s, unused prefetch +1.84 GB (`w0-F8e-a.md:5`) | **DEAD**; not math anyway |
| `CpuMatmul` / `CpuDequant` / `CpuColumnSplit` — Accelerate `cblas_sgemm` + NEON dequant, bitwise vs GPU tile | **absent from shipped tree** (`ls wt-59-t4i/runtime/ops/` → no Cpu* files); present in `wt-58-optrace`, `wt-64b`, `wt-65s2` (`CpuMatmul.hpp:1-12`, `CpuColumnSplit.hpp:3-17`) | `SPLASH_PREFILL_CPU_SPLIT=1`, default **off**; `_MIN_ROWS` default 512 (`CpuColumnSplit.hpp:14-17`) | 15 GB **prefill**; microbench E2E `-0.20 s` paste5k (3/5, gate needed 4/5), `-0.29 s` paste8k (5/5), followups unchanged (`58-prefill-800-exact/tasks.md:47`; `implementation_notes.md:1172-1182`) | gate requires ≥512 rows; decode has ≤8 rows (`FACTS.md:73-75`) so it **cannot fire**; bitwise identity proven only for 8 formats (`CpuColumnSplit.cpp:53-58`) — expert formats IQ2_S/IQ3_XXS/IQ3_S/Q2_0/IQ4_NL not in that set (`FACTS.md:68-69`) | **HALF-BUILT, NOT SHIPPED, PREFILL-ONLY** — the real L28 artifact |

P-core readers at `QOS_CLASS_USER_INTERACTIVE` (`SsdReaders.cpp:523`), shipped 8 demand + 6 ahead readers
(`splash-chat:31`), compiled 1 MiB ahead pieces tuned on an M5 Max (`ExpertStore.cpp:290-296`): any CPU matvec pool
lands on the same cores as the readers and the 5.77 GB/s read path (`FACTS.md:16`). P15 (SME saturates at 2 threads,
3.23 TFLOPS), P16 (whole-layer CPU dense built + rejected) and P17/D18 (readers already P-core, repacks are GPU
kernels) are killed at `70-sixteen-at-10gb/ideas/SIXTY_LOG.md:394-414`. No new-hardware idea is involved.

---

### IDEA 1 — Extend the accepted `CpuMatmul` path from prefill to arriving MoE expert tiles (T19e / T21c)

- lens / stance: L28 / archaeologist. This is the unbuilt continuation of a **built, bitwise-accepted** mechanism, not a fresh port: `CpuMatmul.hpp:3-12` states the CPU math is bitwise equal to the GPU tile; `58-prefill-800-exact/tasks.md:47` records T21b ACCEPTED with identity x3 = ref and sabotage detected. `58/.../tasks.md:44,49` list T19e (routed experts on CPU) and T21c (CPU share of expert tiles) as **open, never done**. At 10.7 GB the CPU is idle during ~140 ms of reads per cycle (`FACTS.md:131-133`), so the capacity that prefill lacked is free.
- mechanism: hook arrival completion (`ExpertStore.cpp:4094-4117`, host step that calls `impl->load`); for each missed expert run `cpuMatmulBf16` / a new expert-format `cpuDequantRows` over gate/up/down into a fixed-order combine buffer keyed `(cycle, block, row, rank)`, and drop that expert's main-pass MoE tiles. Keep `moe_expert_load` filling the arena for later hits. Add **zero** new GPU events/host steps (one costs ~3.5 ms/cycle, `w1-L28-inte.md:37-38`). First work item is a `CpuDequant` extension: current proven set is Q4K/IQ4XS/Q5K/Q6K/Q80/Q40/BF16/AF8G32 (`CpuColumnSplit.cpp:53-58`), missing IQ2_S, IQ3_XXS, IQ3_S, Q2_0, IQ4_NL (`FACTS.md:68-69`).
- exact because: bitwise, not merely "fixed order". The dense precedent has identity md5 x3 = reference and 0 mismatches (`58/.../tasks.md:47`, `ane_exact_math.md:317`). For experts this is **not yet established**: it requires bit-identical dequant for the five missing formats and the same fp32 accumulation/bf16 store. The earlier failure (T19d, `tasks.md:43`) was a cross-layer look-ahead race, not the same-step split; R20 replaced and repaired it. No route, top-k, acceptance rule or quant-format change.
- memory delta: +~4 MB combine buffers (8 rows × 2560 × 2 B × 48 layers × 2, DERIVED from `FACTS.md:66-67`), from the 0.35–0.40 GB non-Metal residual (`FACTS.md:60`); total ≤10.7 GB. T21b's 96 MB scratch (`CpuColumnSplit.hpp:38`) was funded by a prefill lend — decode has no such lend, so a smaller per-cycle scratch must be carved from the same residual, not added.
- gain arithmetic: from `FACTS.md:15,43,48,131-133` — read term 140.3 ms/cycle, G 32.73 ms/cycle, wall 168.2 ms/cycle, τ 2.055; MoE bucket 16.68 ms/cycle exists only in the 15 GB ledger. Delete all of it: G′=16.05, wall=156.3 ms/cycle → **13.15 tok/s**; misses only (hit 52%, `FACTS.md:14`): 12.5 tok/s. Absolute ceiling if *all* fixed work hides under reads: 14.65 tok/s (`FACTS.md:139`). CPU capacity is not binding: 8.27 GFLOP/cycle (DERIVED, `w1-L28-inte.md:52-55`) at the measured 2.40 TFLOPS CPU (`EXTREME_LOG.md:117`) = 3.45 ms/cycle, well inside 140 ms — but expert-format dequant overhead is a GUESS. **+2–8% band, far below 24.4**; one extra host step (+3.5 ms) erases most of it.
- dead-list check: closest = README item 15 `cpu-experts-on-arrival` (`F8a-a.md:21`: PARTIAL, gate ≤0.5 ms/expert/token and ≥+8% tg/s never measured), 67 per-arrival compute KILL (`F8c-b.md:12`: whole MoE bucket only 16.7 ms, ~3.5 ms per extra host step), and P16 (`SIXTY_LOG.md:401-408`: built + rejected). Changed condition with a number: T21b proved bitwise equality on real weights with identity x3 = ref (`58/.../tasks.md:47`), which P16 lacked, and the CPU has ~140 ms of idle read window per cycle. This changes *feasibility*, not the *bound*: the 16.68 ms bucket and the 3.5 ms/step cost still cap the gain at ~13 tok/s. No changed condition invalidates the 2× kill.
- cheapest offline test: extend `cpuDequantRows` for the five missing formats, compile `CpuMatmul.cpp`/`CpuDequant.cpp` standalone (no model, no GPU load), and bit-compare dequant + matvec output against a saved Metal per-expert dump over one cycle's miss set from `69…/t3/oracle/routes.jsonl`. Gate: zero byte differences at 6/6 formats (sabotage one format and confirm the test fails), and projected ms/cycle saved > 3.5 ms. Kill otherwise.
- confidence: **high** that the 2× kill stands; **med** that bit-exactness is achievable (the dense precedent exists, five formats do not); **low** that the live gain survives one host step.

### IDEA 2 — CPU arrival bit-repack of `moe_expert_load` (the exact-by-construction L28 remnant)

- lens / stance: L28 / archaeologist. This is the only CPU-compute path in the shipped tree that needs **no** floating-point identity proof: `gguf_repack_group` (`gguf_repack.metal:38-209`) is a pure bit-field permutation of quant planes, and `moe_expert_load` is its GPU wrapper (`ops/MoE.cpp:704-710`).
- mechanism: when a miss lands in staging, repack its three projections into the arena slot on a low-QoS CPU pool instead of dispatching `moe_expert_load`; keep the arena and slot bookkeeping unchanged. No new event — fold into the existing arrival host step, or a separate low-QoS queue so P-core readers (`SsdReaders.cpp:523`) are not delayed.
- exact because: integer bit manipulation only; a C/NEON port can be proven byte-for-byte against the kernel output for all six expert formats (`FACTS.md:68-69`). No FMA, rounding, routes or acceptance rule involved. This is strictly safer than Idea 1's exactness gate.
- memory delta: 0 MB (reuses the existing 0.220 GB staging and arena, `FACTS.md:53-54`).
- gain arithmetic: 2.59 ms/cycle @15 GB (`FACTS.md:43`), ≈5.27 ms/cycle @10.7 GB by staged-byte scaling (DERIVED, `w1-L23-phys.md:15`). G 32.73→27.46, wall 168.2→162.9 ms/cycle → **12.61 tok/s (+3.5%)**; conservatively using 2.59 ms → 12.41 tok/s. Dominated by L23/L25 offline pre-conversion, which removes the kernel *and* frees staging into ~112 extra arena slots (`w1-L25-inte.md:42-48`).
- dead-list check: closest = 70 "persistent repack" KILL/PARTIAL (0–25%, needs a "no overhead margin" waiver, none measured — `F8c-b.md:73`, `EXTREME_LOG.md:70-71`) and README item 20 (~5% max for all fixed plumbing, "no CPU copy: staging→arena is a GPU kernel", `README.md:24`). Changed condition: per-arrival repack adds no persistent state and no new host step, but the ≤5% ceiling still holds and the offline-conversion alternative is better. No changed condition invalidates the kill.
- cheapest offline test: compile a C port of `gguf_repack_group`, feed one cycle's native expert rows from `experts.bin`, byte-compare against a saved Metal repack dump, and time 971 MB of repack on M4 Pro. Kill if any byte differs, if it exceeds 5.27 ms/cycle, or if it delays read completion.
- confidence: **high** bit-exactness, **high** that it cannot reach 24.4, **med-low** that it beats the L23/L25 offline route at all.

## Coordinator takeaway

The archaeology changes the *exactness* debate, not the *speed* verdict. A bitwise-accepted CPU-SME kernel exists on
disk (`SPLASH_PREFILL_CPU_SPLIT`, T21b) and is provably compatible with fixed-order exactness for dense prefill; the
unbuilt T19e/T21c continuation is the right place to spend a kill test if anyone insists on L28. But at 10.7 GB the
matvec bucket is ≤16.68 ms/cycle against a 140 ms read term, so even *free* CPU expert compute caps at ~13.2 tok/s
and perfect overlap of all fixed work caps at 14.7 (`FACTS.md:139`). The only bit-exact-by-construction CPU path,
arrival repack, is ≤+0.4 tok/s and dominated by L23/L25. Rank L28 below the byte/capacity lenses; if pursued at all,
do it as a flag-gated offline bit-identity gate first (five missing dequant formats), never as a headline 2× stage.
