# L29 / archaeologist — ANE for anything bit-exact

## Bottom line
Zero actionable ideas. The engine already contains a large, mostly-finished ANE FFN splitter that is flag-ON by
default but structurally cannot run on the shipped MoE model, cannot run on decode rows, and is not bit-exact.
MEASURED at the shipped 10.7 GB config it touches **0 bytes/token and 0 ms/cycle**. Every other exact ANE route
(drafter, row bookkeeping, dequant, router prediction) is already killed on disk with numbers. ANE cannot be part
of the 12.19 → 24.4 tok/s path.

### IDEA Dormant ANE FFN splitter (flag on, model-gated off) — KILL, not a proposal
- lens / stance: L29 / archaeologist

- mechanism: Real machinery exists in `wt-59-t4i`: `runtime/ops/AneFfn.cpp` (731 lines),
  `runtime/ops/AneFfnCalibration.cpp`, `runtime/ops/AneFfnMeasurement.cpp`,
  `runtime/engine/AneFfnStartup.cpp`, `runtime/ane/{Program,Handoff}.mm`, `runtime/metal/kernels/prefill/ane_ffn.metal`.
  It splits a **prefill** chunk's dense SwiGLU FFN by intermediate channel: GPU runs leading channels, ANE runs
  the rest as a W8A8 program (`AneFfn.hpp:28`), weights requantized by GPU kernels one layer ahead; a shared event
  orders ANE evaluation between GPU input pack and join; a breaker retires the split if it loses to GPU alone
  (`AneFfn.hpp:24-26,79-83`). Flag `--ane on|off` defaults **on** (`NativeArguments.hpp:58`,
  `NativeArguments.cpp:197`, `main.mm:209`). Three gates make it a no-op here:
  (1) `AneFfnStartup.cpp:36` refuses any non-dense target ("the target's FFN layers are not all dense") and
  `Runtime.cpp:4670-4676` builds the layer list only from `Qwen3_8Weights` — the shipped model is MoE
  (`MODEL_ID = …Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`, `~/.kaplumba/bin/splash-chat:20`; 24,576 experts,
  2,362 slots, MEASURED in `69…/BASE_1/result.json:status_idle.streamed_experts.*`).
  (2) `AneFfn.hpp:43` `kMinimumRows = 512` (prefill chunks only); decode has 1–8 rows (τ=2.055,
  ≈2.3 verify rows — FACTS.md:15).
  (3) Tuned for other silicon: `AneFfn.cpp:34-51` calibrates on **M5 Pro/Max, M6**, not this M4 Pro.

- exact because: It is *not*. This split is explicitly approximate: `AneFfn.cpp:178-183` allows 10% relative-RMS
  error and documents 2.5–2.8% int8 error on Qwen3.8-27B. Greedy tokens would not be guaranteed identical, so it
  is barred by the assignment's exactness rule regardless of the row/model gates. Bitwise-exact ANE math is
  impossible on this box per `spec/ideas-25tps/58-prefill-800-exact/ane_exact_math.md:36` (NO-GO, 44.2% of elements
  differ ≥1 ULP; non-IEEE tree accumulation). No downstream acceptance check can restore identity: the GPU
  re-runs a failed chunk, but a passed-but-different chunk changes tokens.

- memory delta: **0 MB** for the split; BASE MEASURED `status_idle.memory_plan.model.memory.ane_ffn_bytes = 0`
  and `memory_plan.budget.ane_ffn_bytes = 0` (`69…/BASE_1/result.json`, parsed with python3; total stays 10.70 GB,
  FACTS.md:17). There is no ANE surface or program to free/repurpose.

- gain arithmetic: MEASURED at BASE (`result.json:status_idle.ane_ffn.*`): `share=0`, `minimum_rows=0`,
  `split_commands=0`, `evaluations=0`, `ane_ms=0`, `reruns=0`; no step delta sets any ANE field. So Δbytes/token
  = 0 and Δtok/s = 0 (DERIVED). Need 472.6 → ≤185 MB/token (FACTS.md:31-34); ANE changes none of it. Upper bound
  even if a *perfect* ANE path hid all fixed GPU+host work: FACTS.md:137-138 gives 14.7 tok/s at h=1, far below
  24.4 — ANE can only ever touch the fixed-time term (FACTS.md:35 dense GGUF 15.22 ms @15 GB), never the 650 GB
  of SSD reads that dominate the 81.85 ms/token. DERIVED, not measured.

- dead-list check: `spec/ideas-25tps/18-ane-drafter/feasibility.md:25-36` HARD NO-GO (strict serial dependency;
  ANE collapses at draft batch M=8; split adds GPU↔ANE syncs; net −3% to −8%); `README.md:27` lists idea 18 as
  gated, never landed. `58-prefill-800-exact/ane_prefill.md:17-26` ANE cannot help prefill under the exactness
  rule; its dispatch is 200–500 µs vs GPU thin kernels 30–90 µs (`ane_prefill.md:26`), while decode's
  `moe_gather_rows_list` is only ~93 µs/dispatch (`ane_prefill.md:82-88`, KILLED). Blockwise quant (blk32–blk512)
  falls back to **CPU**, not ANE (`evidence/t5/ane_placement_timing.log:57-76`); only 2048-row whole-row affine
  shapes are fast (same file:49-56). ANE+GPU concurrency does not help: ANE median degrades 5.90 → 6.65–6.83 ms
  with GPU busy (`evidence/t5/gpu_ane_concurrency.log:6-42`). "ANE frees RAM" killed as a wrong premise
  (`67-decode-2x/discussion/01-codex-log.txt:98`). FACTS.md:113-122 dead list has no live ANE item. Changed
  condition since the kills: none — still M4 Pro, still exactness-mandatory, still 24 GiB, still MoE decode.

- cheapest offline test: done in this read-only pass, no model needed. (a) Parse BASE `result.json` status keys
  listed above — all zero. (b) Read `Runtime.cpp:4670-4676` + `AneFfnStartup.cpp:36` to confirm no MoE path.
  (c) Re-run the grep on any other 10.7 GB `result.json` if coordinator wants a second sample; predicted outcome
  is identical. A future forcing test would need to fabricate `Qwen3_8Weights` layers, which our model does not
  have — not applicable.

- confidence: **high** — direct source gates plus a MEASURED zero in the shipped baseline, corroborated by two
  on-disk NO-GO reports.

## Why no second ANE idea survives (all kills, with numbers)
1. **Bit-exact ANE math**: impossible — `ane_exact_math.md:36`; 44.2% elements differ ≥1 ULP (`:19`).
2. **ANE drafter**: dead — `18-ane-drafter/feasibility.md:25-36` (serial dependency; M=8 utilization <10%;
   9.0 ms ANE+GPU split vs 5.5–7.0 ms GPU today).
3. **ANE router/prefetch steering** (the only exact use: prediction never changes weights): equivalent to L21;
   already flat live — 72 D30 hit +5 pt but tok/s unchanged because bytes did not fall (FACTS.md:25-26,114).
4. **ANE integer bookkeeping / dequant**: dead — 200–500 µs dispatch > 93 µs kernel (`ane_prefill.md:82-88`);
   dequant breaks exactness and would expand 15.5 GB to 31 GB (`ane_prefill.md:98-108`).
5. **Memory**: no ANE bytes exist to reclaim (BASE `ane_ffn_bytes = 0`), so no reshuffle lever either.

No new hardware is proposed; this report kills a dormant mechanism and closes the lens.
