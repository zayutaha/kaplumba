# T1 feasibility: joint speed and active-memory gates

## Finding

The gates are not jointly demonstrated by any existing candidate. There is a plausible research path, but it needs a large prefill-kernel gain and a substantially better expert-residency policy at the same time. The strongest first falsification experiment is the already-scoped M64 prefill dispatch trial: it changes no weights or memory layout and directly tests the largest measured prefill cost. It cannot by itself close the 8 GB memory gap or prove 1,000 tok/s.

```text
8K cold prefill:  13.2 s measured GPU work  -> <= 8.19 s gate (−38% total time)
16K cold prefill: 27.5 s measured GPU work  -> <= 16.38 s gate (−40% total time)
Decode:           16.0–18.4 ms/output      -> < 10 ms/output (>100 tok/s)
Memory:           prior mapped-process sum 5.62 GB, with file residency unmeasured
                  cap = 8.00 GB including those pages; prior ready stack 13.84 GB
```

A useful mental split is: the prefill target is mainly compute-bound; decode is a mix of weight reuse, expert misses, and verification work; memory is dominated by the expert store and weight images. No one setting previously tested met all three.

## Evidence labels and limits

- **Measured** means captured from this repository's Inkling evidence at the named model/build, or from a production-kernel fixture. **Derived** means arithmetic from those values. **Assumption** means a candidate bound requiring an experiment.
- The served baseline is Inkling-2-Mini target SHA `b79c514d…`, layout SHA `7c5b89bd…`, Splash build `src-0fd8c23…`, BF16 KV, 8 GiB expert cap. The 8K/16K profiles used the exact prompt token files and a production-executor profiler, but profiling data are attribution, not normal request timing.
- No model was loaded and no live request, GPU job, or service action was performed for this report. No result below is a new measurement.

## Prefill budget and achievable reduction

The joint acceptance requirement is at least 1,000 newly processed cold prompt tokens/s for every sample. Using exact measured prompt sizes gives these maximum elapsed times:

| Prompt tokens | Gate time at 1,000 tok/s | Ordinary cold median | Profiled fused GPU | Required total-time reduction | Largest measured work |
|---:|---:|---:|---:|---:|---|
| 8,189 | 8.189 s | 13.27 s (baseline series 13.27–13.38 s) | 13.246 s | 38.3% from median wall; 38.2% GPU | M32 MoE gate/up + down 7.337 s (55.6%) |
| 16,379 | 16.379 s | 27.85 s (27.83–27.89 s) | 27.525 s | 41.2% from median wall; 40.5% GPU | M32 MoE gate/up + down 14.635 s (53.4%) |

At the goal time, the non-MoE part of the measured GPU profile alone is 5.909 s (8K) and 12.891 s (16K), leaving only 2.280 s and 3.488 s for MoE if everything else were unchanged. That requires the MoE pair to run about **3.22×** (8K) and **4.20×** (16K) faster. This Amdahl bound is a useful warning: merely making the dominant kernels 20–40% faster cannot meet the gate. It is not a proof of impossibility because multiple costs may change together.

Ordinary cold prefill evidence (`spec/inkling-performance-100tps/evidence/cold-prefill-baseline.jsonl`) is 599–604 tok/s at 1K, 623–624 at 2K, 612–617 at 8K, and 587.5–588.6 at 16K. Thus the required rate multiplier is about 1.62× at 8K and 1.70× at 16K. Historical 8K/16K ordinary medians are 616.4/587.9 tok/s.

The 8K profile attributes 55.6% of GPU time to `moe_expert_gguf_m32_gate_up_s0_softcap4_25` plus `moe_expert_gguf_m32_down_s0`; 16K attributes 53.4%. Q6K prefill is 11.4%/10.9%; relative attention 10.8%/14.3%. `moe_expert_load` is below 1% of prefill GPU time. This makes expert SSD streaming improvements alone an unlikely prefill answer.

**Fresh candidate, not a result:** choose existing M64 MoE pipelines on 20-core Apple9 only for large prefill route counts. The source calibration currently keeps M32 on Apple9; the M64 functions are already in the installed metallib. Production M32/M64 fixture output was bitwise equal at 1,024 and 2,048 rows, but no M64 speed result exists. The M64 experiment is credible only as a test; the required 3.2–4.2× reduction in the MoE portion is demanding. Other combined gains (kernel, avoiding copies, row reuse) could help but have no measured Inkling candidate result.

## Decode work, bytes per useful token, and break-even

The baseline nine sampled 256-token runs are 54.3–62.6 tok/s (median by case 55.3–60.7), meaning 16.0–18.4 ms per emitted token. The acceptance limit is strictly below 10 ms/token, a 37.5–45.7% time reduction against those endpoints. A saved `/status` current decode batch has 4 output tokens, 3 drafted, 2 accepted, and 42.510625 ms wall: 10.63 ms per output token. This is one snapshot, not a stable throughput result.

The profile's B1 decode cycle measured 50.51 ms wall for four output tokens (12.63 ms/output), with 49.59 ms fused GPU. It read 186.74 MiB in the reported cycle, or **46.69 MiB per emitted output token** for that diagnostic cycle. The status lifetime counters separately imply 0.935 MB per loader invocation (1.182 TB / 1,264,770 loads), which cannot be multiplied by the GPU reprojection dispatch count to estimate bytes per cycle. The required missing observation is a matched per-request delta of `streamed_experts.decode.read_bytes`, `read`, and output/accepted token counters for each seeded sample, with `read_ahead` broken out. Count bytes per emitted token and per accepted draft token separately.

The saved batch indicates 2 accepted draft tokens among 3 proposals and 4 emitted outputs. A useful-token denominator is emitted output count (4); an acceptance-efficiency denominator is accepted draft count (2). Under that single batch, 0.667 of proposals were accepted, while 2/4 outputs came from accepted draft tokens. The B1 profile is four outputs/cycle but does not report accepted proposals for that same cycle. Consequently, it cannot yield a reliable byte count per accepted draft token.

**Measured cycle-cost attribution:** in B1, the named draft kernels (`draft_attention_*`, `draft_select_*`, `draft_conv`, draft commits, and `draft_verify_rows`) sum to roughly 0.75 ms GPU, about 1.5% of the 49.59 ms cycle. Target verification includes 46 `moe_expert_load` dispatches at 4.333 ms total (8.2%) and 94 M8 gate/up + 94 down dispatches at 21.571 ms combined (43.5%). Thus the draft compute itself is not the large observed cost; target verification and expert traffic dominate. `decode_accept_tree` is 0.005 ms. These are kernel GPU attribution only; host waits and distribution of accepted rows need matched request data.

A defensible break-even equation is:

```text
T_spec(K) = T_draft + T_verify(K) + T_load_wait(K) + T_sampling/commit
speculation helps iff E[T_spec(K)] / E[emitted tokens] < E[T_target_one_token]
rate gate additionally requires E[T_spec(K)] / E[emitted tokens] < 10 ms
```

For B1, measured total cycle wall is 50.51 ms / 4 = 12.63 ms per output, so the sampled rate gate needs at least 20.8% lower cycle time if four outputs/cycle remain representative. Against the baseline 54–63 tok/s samples, the needed reduction is larger (38–46%). The same-cycle plain-target cost `T_target_one_token`, accepted-token distribution, and matched per-kernel host wait are not recorded, so a numeric speculation-vs-no-spec break-even cannot be established without those observations. Use an exact, same-seed candidate comparison; do not infer it from a greedy run.

## Active memory ledger (decimal bytes unless GiB is explicit)

The gate is 8,000,000,000 bytes across native engine, API, Studio, helper processes and attributable resident file cache, less only live KV allocations counted once. Current baseline and mapped-candidate numbers come from different builds/runs, so the ledger below is a bound and not a single matched snapshot.

| Item | Bytes / evidence | Treatment for the 8 GB gate |
|---|---:|---|
| Expert arena | 8,096,890,880 | Include; mutable GPU-visible slots, current 8 GiB cap's arena portion |
| Expert staging | 492,830,720 | Include separately; data is copied from source reads here before slot repack |
| Target nonexpert weights | 1,901,786,640 B derived as 10,491,508,240 target weights less 8,589,721,600 B expert arena plus staging | Planning estimate; 10,491,508,240 is the reported target allocation, not a sum of all stored tensor bytes |
| Draft weights | 428,015,616 | Include; used in decode and prefill capture |
| Vision weights | 639,844,352 | Include while resident; lazy/idle release only changes idle state |
| Lane state | 48,431,104 planned | Include; actual state pool in earlier status was ~75.9 MB, so use measured allocation on final run |
| Shared prefill scratch | 1,149,845,504 planned | Include during prefill. Four chunks currently charged at ready; not context-dependent graph storage |
| Shared decode scratch | 47,038,464 planned | Include during decode |
| Pipeline + runtime reserves | 805,306,368 | Not an allocation and not physical bytes; do not add to footprint. It is a governor reserve only |
| Native engine process | 13,218,696,624 B OS ready measurement on the 2026-11-29 fresh boot | Repeat during active inference; internally reported allocation is a separate measure |
| API + Studio | 590,891,504 + 27,394,696 B OS ready measurements on that same boot | Include both and any additional helper |
| Active KV | Fresh boot reported zero active KV and one 157,286,400 B allocated extent (25 pages × 6,291,456 B) | Exclude once only to the extent physically substantiated. Do not subtract 4.61 GB planned KV capacity |
| File-backed resident pages | No per-file/page-residency total captured for the complete mapped service | Include attributable pages; do not assume they are free or add whole file size blindly |

The target-minus-expert planning estimate above uses the reported 10,491,508,240 B target allocation and the 8,589,721,600 B arena plus staging sum. Its arithmetic is 1,901,786,640 B. The reported cap of 8,589,784,592 B is slightly larger than the arena plus staging sum. The approximate tensor analysis independently gives 9.52 GB total expert tensor bytes and ~1.9 GB non-expert target tensors; the mismatch between tensor bytes and runtime cap is expected because not all experts are resident and plan formats/padding differ.

At fresh-start ready state, the three contemporaneous OS process footprints sum to **13,836,982,824 B**, before any separate attributable cache. Even crediting all 157,286,400 B of the empty KV extent leaves about 13.68 GB. This refers to the historical ready state and is not matched active-memory acceptance evidence. A mapped T7b candidate summed process footprints to **5,621,864,832 B (5.62 GB)** at zero KV, apparently under the cap; however `top` showed 23 GiB used, 477 MiB unused, 11 GiB wired, swap 1.745 GiB, and 42% free under `memory_pressure`. It failed speed (~11 tok/s in a short smoke, with no visible first token) and did not prove total memory: the missing attributable file-page observation is decisive. Do not call this an 8 GB pass.

A second lower-bound view shows why a joint design must be radical. Excluding expert cache but including ~1.90 GB target nonexperts, 0.428 GB draft, 0.640 GB vision, 1.150 GB prefill scratch, 0.047 GB decode scratch, ~0.05–0.08 GB lane/state, and ~0.49 GB API/Studio leaves about **3.3 GB** for the expert arena, staging, and any file-backed expert pages. This sum is a derived planning estimate (not one matched measurement); reserves are excluded because they are not allocations. Current expert arena+staging alone is 8.59 GB. At a 6 GiB cap the ready footprint was still 10.76 GB and decode 36–45 tok/s; at 7 GiB it was 11.86 GB and 45–49 tok/s. A previous 4 GiB screen reached ~8.2 GB but only 22.8–23.7 tok/s on a different session. These measurements reject simple smaller fixed arenas as the combined solution.

### Copies and residency

- Production expert reads stage bytes before repacking into arena slots. A correct ledger counts staging plus resident slots while both coexist; file-cache pages for the source are a third possible copy.
- T6b's isolated mapped expert-plane fixture reduced process `phys_footprint` by 573,439,988 B (42.1%) with essentially identical M32 timing (<0.03% difference), but page faults and zero block I/O showed OS-cache hits. It did not measure host-wide saved RAM or cold SSD latency.
- T7b whole-image mapping lowered summed process footprint to 5.62 GB but shifted residency into file-backed pages and caused host pressure to shrink the expert floor from the ordinary 8.59 GB toward 3.46 GB. That candidate failed the serving screen. This is a rejected prior setting, not evidence against a fresh bounded residency design.
- T7 memory trimming / lazy vision and prefill-scratch release can save idle or limited scratch bytes; these do not release the always-used expert target and do not approach the active multi-GB gap by themselves. Memory reserves are accounting, not RAM.

## Joint candidate assessment

| Design idea | What it can plausibly address | Constraint / evidence | T1 judgement |
|---|---|---|---|
| Exact streamed/compressed storage with bounded residency | Keep only the next/current layer's required experts hot; exact lossless encoding/repack could reduce bytes; staged reads may be smaller | The current production path uses packed experts, with 8 GiB arena, 0.493 GB staging, 86% prefill and 99.3% decode expert hit rates at baseline. Lower 6–7 GiB caps lost 20–33% decode. A layer-only design must fit ~3.3 GB total expert residency + staging + any source pages and still avoid SSD stalls | **Possible only as a new design, unproven and high risk.** Streamed expert bytes are not free if mmap pages stay resident; must measure physical file cache and read latency. Need an observed expert-reuse trace and matched host/SSD bytes per accepted output. No existing “compressed” candidate changes formats without quality/format implications; restrict to lossless byte-preserving storage or exact reconstruction. |
| Reuse loaded weights across verify/prefill rows | Amortize expert read/load and weight fetch across many routed rows; potentially strongest for large prefill | Production `MoE` already groups routes and M32/M8 kernels consume multiple rows; 8K profile's expert load <1%, so prefill gains must come from compute kernel throughput (M64 candidate) rather than SSD reuse. Decode B1 has 94 M8 gate/up + 94 down dispatches for one 4-output cycle, and its row/reuse cost needs instrumentation | **Plausible, but much of the basic reuse already exists.** Need compare unique expert bytes and kernel time per row at exact Inkling shapes; avoid claiming an additional reuse factor without this measurement. |
| Eliminate copies / overlap memory lifetimes | Remove staging/source duplication; alias non-overlapping scratch | T6b maps planes with ~0.573 GB isolated process-footprint reduction but no host-memory proof; scratch analysis estimates 0.19–0.22 GB safe-ish aliasing and up to 0.457 GB optional extension release, with exactness/lifetime risks. T7b showed mapped full images can simply move bytes to the OS cache | **Useful tens/hundreds of MB, insufficient alone.** Must use process plus host page-accounting; preserve a fail-first alias identity gate. |
| M64 for large prefill | Speed up ~53–56% measured MoE compute without changing weights or memory | Existing M64 production symbols and synthetic bitwise parity; 20-core Apple9 speed not measured. Required Amdahl reduction in MoE part is about 3.2–4.2× if other work stays fixed | **Highest-information first experiment.** A win may still be too small; no assumption that M64 is faster on this device. |
| Prior 6/7 GiB fixed expert caps | Reduce resident process memory | Measured decode lost 20–33%; active stack still >8 GB. Prior rejected setting | **Rejected as-is.** Do not treat as the fresh bounded-stream design. |

**Combined plausibility:** a purely memory rearrangement cannot fix a 38–41% prefill deficit, and a prefill tile change cannot fix the ~6 GB ordinary memory gap. A successful design likely needs both (a) several-fold MoE prefill speedup via kernel/row reuse plus possibly other exact costs, and (b) a new expert policy that keeps physical resident source pages bounded while matching or exceeding current decode's reuse. The 100 tok/s decode gate compounds the memory constraint because smaller resident sets already cause large stall losses. No current evidence proves this combination impossible, but current candidates provide no positive evidence that it is achievable.

## Source paths and measurement sites for T2

Read-only source root used: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` (the checked-out Splash profile source). Exact installed binary/metallib is under `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/`.

| Question | Production source / dispatch site | Measurement needed |
|---|---|---|
| M32/M64 prefill dispatch | `runtime/ops/KernelCalibration.hpp` (`KernelCalibration::of`), `runtime/ops/MoE.cpp` (`selectMoe`/plan), existing M32/M64 pipeline names in profile; `runtime/model/QwenTarget.hpp` grouped prefill flow | Record actual pipeline names/counts; matched cold 8,189/16,379 tok/s, medians/spread, exact model output and footprint |
| Expert layout and route grouping | `runtime/model/ExpertStore.cpp` (`route`, `stage`, `readAhead`, `cycleLoad`), `runtime/model/ExpertChunkLayout.hpp`, `runtime/model/WeightSource.cpp`, `runtime/ops/MoE.cpp` | Per-request/per-load unique routed, hit/miss, resident, staging, read-ahead useful/wasted bytes, host wait; matched `read_bytes` delta |
| Decode draft/verify | `runtime/model/Runtime.cpp` decode cycle, acceptance and counters (`accepted`, `drafted`, output); `runtime/model/Model.hpp` verify rows; `runtime/model/DFlashDraft.cpp`; `runtime/metal/kernels/decode/sampling.metal` | Per-cycle proposal, accepted, emitted, target verify rows, draft GPU, verifier GPU, host wait, read bytes, wall; sampled same-seed candidate output/distribution gate |
| Weight images/copies | `runtime/model/GgufImage.cpp`, `runtime/model/WeightImages.cpp`, `runtime/model/WeightSource.cpp`, `runtime/metal/MetalBackend.mm` no-copy buffer wrapping | Byte ledger at load/ready/active/release; `footprint` per PID and file-backed residency by mapping; `top -l 1 -n 0` plus `vm.swapusage`; never infer total RAM from one process |
| Prefill scratch/alias | `runtime/model/RuntimeArenas.hpp`, `runtime/model/Inkling2LoopSteps.cpp`, `runtime/model/Runtime.cpp` prefill command setup | Allocated vs live bytes by arena and phase; test poisoned restore/alias, greedy identity and exact failure under a live-range sabotage |
| Stack accounting | `runtime/engine/Status.cpp` memory categories; API and Studio process tree | Same-time process tree, `/usr/bin/footprint` per PID, actual KV pages once, mapped-file page residency/host pressure; report an upper bound with uncertainty |

### Exactness and sabotage gates

- For any kernel selection, assert the production dispatch profile includes the candidate pipeline on qualifying 8K/16K prefill and excludes it on decode/short inputs. Compare actual output buffers bit-for-bit on exact Inkling inputs where supported. Sabotage: force the calibration back to M32 or deliberately perturb one candidate output; the dispatch/equality test must fail with the named pipeline or first byte mismatch, then restore and rerun.
- For storage/copy/lifetime changes, compare same-build exact output and weight-image bytes on load/release/restore. Sabotage: skip one required staged read or alias two simultaneously live scratch tensors (or corrupt one mapped output byte); require a diagnosable mismatch, then restore and rerun.
- For sampled speculation, greedy identity alone is insufficient. The candidate must preserve the target distribution. Use fixed seeds and compare sampled output/statistical exactness at the target's actual sampling path, including rejected and partially accepted draft paths. Sabotage: force acceptance of a known mismatching draft token or perturb a verifier logit; the distribution/equality gate must fail, then restore and rerun.
- Do not report coverage until the relevant production entrypoint is deliberately broken and the test fails diagnostically. No sabotage was run for this T1 report.

## First experiment and stop thresholds

T2's highest-information first experiment is a focused, isolated M64 dispatch trial, reusing the already-installed production metallib. First prove the candidate pipeline is reached and production M32/M64 bitwise parity plus sabotage failure; then run matched interleaved baseline/candidate cold 8K and 16K samples with exact prompt hashes and the full memory ledger. No model load/live service is authorized by this T1 worker; the coordinator must follow the parent spec's single-model and temporary-launch constraints before any inference.

- **Early stop:** fail if candidate dispatch is absent, exactness fails, or candidate output differs; restore baseline immediately.
- **Candidate-value screen:** retain M64 for further joint research only if median prefill improves beyond paired baseline spread at both lengths, does not increase active memory, and there is no decode regression. A result under 10% total prefill gain is a weak screen and does not justify projecting the 1,000 tok/s gate; even 20% total gain leaves a large gap.
- **Joint gate:** do not call feasibility established unless every 8K/16K sample reaches the derived 8.189/16.379 s budgets, decode samples exceed 100 tok/s, and the same build's measured stack upper bound including attributable file pages and excluding only measured live KV is <=8,000,000,000 B.
- For fresh bounded streaming/compression, first require a no-model trace/replay or isolated fixture to show a feasible working set <= about 3.3 GB for all expert arena, staging, and attributable source pages, and a model-backed A/B to prove timely reads at the same decode rate. If the trace has no layer-level reuse or the measured physical-page upper bound exceeds 3.3 GB, the 8 GB design is not yet supported; the missing observation is the current matched per-layer/per-expert access trace plus page residency.

## Tooling constraints and commands checked in durable evidence

- T1 used only repository reads and arithmetic. The installed Splash source directory is read-only per worker rules. Existing build evidence says `xcrun metal`/`metallib` are unavailable; C++ can compile/link against an existing engine archive and installed production metallib. Existing M64 kernel selection can reuse shipped symbols. The coordinator verified that the OS Metal runtime can compile the existing MoE shader translation unit even without the offline compiler. See implementation notes for scope and remaining parity checks.
- Existing synthetic production comparator command and constraints are recorded in `spec/inkling-m64-prefill-probe/implementation_notes.md` and `spec/inkling-expert-offload-sweep/evidence/t6a-mapped-moe.md`. It proves only deterministic fixture parity, not model quality or full-model speed.
- Memory method: `/usr/bin/footprint -p PID --noCategories` for process `phys_footprint`; `top -l 1 -n 0` and `vm.swapusage` for host pressure context; obtain mapped-file page residency using a reliable OS mapping/accounting tool before claiming a physical upper bound. Never sum `memory_plan` reserves as physical bytes; never subtract KV capacity instead of actual KV allocation.
- The older T1 audit predates the direct restart and restore recipe verified in `spec/inkling-expert-offload-sweep/implementation_notes.md`, T2. Revalidate it against the current service before a separately authorized live window.

## Durable evidence consulted

- `spec/inkling-performance-100tps/evidence/{baseline-summary.md,cold-prefill-baseline.jsonl,sampled-decode-baseline.jsonl,runtime-status-baseline.json}`

## Coordinator follow-up: M64 timing screen

The existing production M32/M64 comparator was rebuilt from Splash commit `5734f9a` against the existing engine archive and production metallib `eb4f453e…93494`. It ran on the 20-core M4 Pro without loading a model. The synthetic fixture used the same AF4G64 weight buffers, BF16 inputs and deterministic routes for both arms. After warmup, 12 pairs at each size alternated which arm ran first. The two outputs were byte-identical at both sizes.

| Rows | M32 median GPU ms (range) | M64 median GPU ms (range) | M64 change |
| ---: | ---: | ---: | ---: |
| 1,024 | 18.692 (18.552–18.853) | 19.271 (19.115–19.523) | +3.10% time |
| 2,048 | 37.471 (37.250–37.844) | 38.193 (37.975–38.499) | +1.93% time |

All 24 pairs favored M32. The separate existing `tiles` screen with different synthetic routes likewise favored M32 at both qualifying sizes. This weakens the M64 path enough to prioritize per-request residency and load tracing before a model-backed M64 trial. Actual Inkling weights, routes, end-to-end prefill and active stack memory were outside the fixture. Raw pairs are in `evidence/m64-paired.log`.

## Coordinator follow-up: lossless expert storage screen

The pinned target GGUF contains 9,523,298,304 packed expert-weight bytes across 48 tensors and eight on-disk formats. I tested three approximately 256 KiB windows per tensor (37,743,888 sample bytes). Zstandard 1.5.7 level 1 or 15, with or without a reversible byte shuffle within each format's quantization block, yielded the following size estimates. The best-per-window estimate chooses the smallest of the four encodings independently for each window and extrapolates each format by its real byte share. Measurements exclude any index, decode workspace, and computation cost.

| Packed format | Stored expert bytes | Sample bytes | Best encoded share |
| --- | ---: | ---: | ---: |
| IQ1_S | 398,131,200 | 2,358,900 | 98.84% |
| IQ2_S | 652,935,168 | 2,358,648 | 100.01% |
| IQ2_XS | 392,822,784 | 1,572,648 | 99.32% |
| IQ2_XXS | 1,051,066,368 | 4,717,548 | 99.12% |
| IQ3_S | 1,167,851,520 | 3,145,560 | 100.01% |
| IQ3_XXS | 1,560,674,304 | 4,716,936 | 99.12% |
| IQ4_NL | 4,013,162,496 | 16,514,442 | 96.60% |
| Q2_0 | 286,654,464 | 2,359,206 | 90.49% |

Best-per-window extrapolates to **9.33 GB packed experts**, about **2.04% saved**. Shuffled level 15 alone gives 9.332 GB. Even if the entire 8 GB cap were available to expert weights, these encodings would exceed it. The current approximately 3.3 GB expert headroom calls for an approximately 65% reduction if every expert stays resident. All sample decodes, including inverse shuffle, matched the original bytes. These results reject the tested general-purpose codecs as the route to all-resident experts and say nothing about the upper limit of a specialized codec. Prioritize a request trace to test bounded residency and quantify the resulting data transfers.

## Coordinator follow-up: bounded prefill paging model

The target's installed config and `Inkling2LoopSchedule::weightLayer` visit 24 weight layers in 48 applications: layers `[0,6)`, then `[6,18)` three times, then `[18,24)`. The GGUF header puts 5,212,864,512 B of the 9,523,298,304 B packed expert bytes in the repeated layers. The largest individual layer is 483,065,856 B. One sweep through the 48 applications with all experts used and no reuse requests 19,949,027,328 B. The current streamed prefill geometry permits four 2,048-row chunks per group, so the recorded 8,189/16,379-token workloads need one/two groups at maximum packing.

With the estimated 3.3 GB expert allowance, reserving the historical 492,830,720 B staging and two largest-layer packed buffers leaves 1,841,037,568 B for experts from the repeated layers. Pinning 1,840,485,888 B of whole experts gives the following source traffic for a full-coverage schedule. The first access to a pinned expert is charged to the request if the pinned pool starts empty. Temporary buffers are reused across layers. This models packed source bytes and counts each chosen pin against the allowance.

| Prompt | Unpinned sweep | Pinned pool starts empty | Pinned pool already loaded | Source time, starts empty at 3.35 GB/s |
| ---: | ---: | ---: | ---: | ---: |
| 8,189 tokens | 19.949 GB | 16.268 GB | 14.428 GB | 4.856 s |
| 16,379 tokens | 39.898 GB | 30.696 GB | 28.855 GB | 9.163 s |

For overlap, model a read of the next layer during computation of the current layer, with the measured GPU time divided evenly across applications. At 2× faster GPU work, the schedule finishes in an estimated 6.72 s and 13.83 s including the first read and final computation, versus 8.189 s and 16.379 s required. With the same assumptions the minimum GPU speedups are 1.63× and 1.69×. Reserving time for host overhead, repacking and attention variation increases those requirements. This calculation shows that the historical SSD byte rate alone does not rule out an exact prefill path within the estimated memory allowance. It provides no new GPU speed, memory, or decode measurement. Native prepared-plane sizes and file residency can exceed this packed-storage calculation. Profile per-layer read, compute and overlap on the real model before committing to whole-layer prefetch. Decode needs its own policy based on actual expert selections across successive verify cycles.

### Actual prefill layer read rate

A storage-only screen read the two full packed expert tensor ranges for each of layers 9, 10 and 15 from the real GGUF with 16 KiB alignment and 4 MiB uncached read pieces. Over three trials per reader count, median bandwidth was 4.889 GB/s for four readers, 4.840 GB/s for eight, and 4.762 GB/s for sixteen. Device counters matched program bytes in eight trials and differed by 49,152 B in one. The four-reader spread was 4.800–4.933 GB/s. These measurements support using four readers as the initial setting for contiguous prefill paging. No GPU work ran in the same screen, and random decode extents have a different access pattern.

At the slowest observed four-reader rate rounded down to 4.79 GB/s, the modeled source traffic for the empty pinned pool takes about 3.40 s for 8K and 6.41 s for 16K. The raw data path can move whole layers fast enough to justify the overlap experiment. This result leaves the earlier, lower rate as a sensitivity case for contention. It does not advance the acceptance counts. Raw timings and counters are in `evidence/prefill-layer-io.log`.

### Concurrent SSD and expert-kernel fixture

Reading six real packed layer sets while running sixteen warm production M32 MoE fixture commands gave 4.755 GB/s median SSD bandwidth, 2.82% below the 4.893 GB/s disk-only control. GPU command time ranged from 0.599 to 0.623 s concurrently versus 0.599 to 0.641 s alone, with no repeatable slowdown at this sample count. The phased run spans overlapped for 0.602–0.610 s. The device read counters agree with submitted I/O volume to within 0.023% on every combined trial.

At the concurrent median, the 16K paging model's 30.70 GB source traffic would take about 6.45 s to move. This result narrows the contention risk for whole-layer reads. The M32 fixture used generated AF4G64 weights, and the disk reader wrote into independent CPU buffers; native repacking, copying into the GPU buffers, causal next-layer timing, total stack memory and end-to-end requests require separate measurement. The fixture used the same model-serving metallib, and each GPU burst still matched a previously computed M64 fixture output byte for byte. Raw timings are in `evidence/prefill-io-gpu-overlap.log`.

### Native expert preparation and revised buffer sizes

The production repack kernels converted original Inkling weights using eight experts from each of the eight actual gate/up and down format combinations. The slot and image byte comparisons against the independent CPU layout reference passed. A deliberately flipped destination bit made the slot test report `PLANES DIFFER` and exit 1 before the clean run. The 32-expert slot batches took 0.75–1.88 ms on the GPU and processed 64.1–81.5 GB/s of packed input. The single-expert slot batches took 0.054–0.097 ms. These are warm GPU preparation timings with source bytes already staged. See `evidence/inkling-expert-repack.log`.

The layout table expands IQ3_S gate/up blocks from 110 packed bytes per 256 elements to 130 bytes. This applies to layers 9, 10, 15 and 21. Their complete prepared expert planes are **536,150,016 B per layer**, rather than the 483,065,856 B packed size. Nominal prepared planes total 9,735,634,944 B across all experts. With two prepared buffers and the earlier staging allowance, the approximate 3.3 GB budget leaves 1,734,869,248 B for pins. Prefer repeated layers whose planes do not expand. A revised whole-expert selection pins 1,731,953,664 B and raises the empty-pool source projections to **16.49 GB for 8K** and **31.24 GB for 16K**, about 3.47/6.57 s at the prior concurrent SSD rate. Simple division using the measured repack range adds 0.20–0.26/0.38–0.49 s of GPU command time as planning sensitivities. Those intervals are not end-to-end timing bounds. Slot groups, allocation alignment, staging copies and overlap dependencies still require verification in a complete candidate.

## Decode-sized read deadlines

A separate read-only fixture selected one, two, four or eight uncached experts at each of Inkling's 48 layer applications and fetched their actual packed bytes. Four readers could work concurrently within an application. Each next application waited for the preceding application's reads, to model demand reads the GPU is waiting on. Three deterministic expert selections per condition gave these medians:

| Simulated misses per application | Aligned source bytes per circuit | Median sum of read-stage times | Three-run spread |
| ---: | ---: | ---: | ---: |
| 1 | 157 MB | 44.33 ms | 43.89–45.86 ms |
| 2 | 315 MB | 80.22 ms | 80.19–80.94 ms |
| 4 | 630 MB | 145.49 ms | 144.99–145.95 ms |
| 8 | 1,259 MB | 277.82 ms | 277.20–278.16 ms |

One simulated miss per application already exceeds the **40 ms wall budget for a four-output verify cycle** before GPU compute or repack. Splitting the fused gate/up projection into two reads took 44.70 ms median at one miss, with overlapping spread versus the coalesced read. Coalescing those extents is not a multi-fold speed path. As an illustrative planning budget, a 30 ms compute cycle with four outputs leaves under 10 ms exposed for reads, roughly ten isolated one-expert stalls at the observed per-stage cost. Eight accepted outputs or earlier fetches change the deadline. Real route skew, repeated experts, disk pressure and already-overlapped reads can change the miss pattern, so this fixture establishes a test threshold rather than a bound on production throughput. Trace actual expert hit order and proposal acceptance together, then replay residence and prefetch policies against the deadline. Raw samples are in `evidence/decode-layer-io.log`.

## Prefill tile cross-check on native formats

A paired 2,048-row fixture exercised the eight gate/up and down combinations identified in the installed checkpoint. It used generated weights in those exact formats and two generated route patterns: a balanced cycle and a shuffle with a temporarily restricted pool. M64 passed all sixteen byte comparisons against M32. Its median GPU time ranged from 0.26% lower to 2.20% higher than M32 by format and route pattern. M64 had a higher median in fifteen of sixteen cases and completed faster in 17 of 144 individual pairs. The four IQ3_S/IQ4_NL model layers use a pair that went 1.40–1.91% slower here. This closes the format-mismatch gap in the earlier AF4G64 timing screen and rules out an automatic M64 switch as a meaningful prefill gain on the measured fixture. It leaves the 1,000 tok/s target open. A bigger change needs a measured reduction in MoE work or a combined reduction across the MoE, projection and attention kernels. Raw timings are in `evidence/native-format-tiles.log`.
- `spec/inkling-prefill-profile/profile_report.md` and `evidence/profile-{8k,16k}.log`
- `spec/inkling-m64-prefill-probe/{spec.md,plan.md,implementation_notes.md}`
- `spec/inkling-expert-offload-sweep/{t1_runtime_audit.md,evidence/cap-screen-2026-11-28.md,evidence/t6a-mapped-moe.md,evidence/t6b-isolated-memory.md,evidence/t7b-mapped-service-rejected.md}`
- `spec/inkling-memory-trim/{implementation_notes.md,research_expert_cache.md,research_fixed_items.md,research_prefill_scratch.md}`
