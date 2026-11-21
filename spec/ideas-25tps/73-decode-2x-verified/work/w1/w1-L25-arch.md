# L25 — GPU kernel ms per cycle at 10.7 GB (stance: archaeologist)

Sources read in full: `FACTS.md`, `LENSES.md`, `SPEC.md`, `WORKER-RULES.md`, `README.md`, F8a/F8e dead reports,
`SIXTY_SHORTLIST.md`, `72/tasks.md`; engine source in `wt-59-t4i` (read-only).

## 1. The bound (agrees with the physicist, not repeated here)

Base 12.19 tok/s / 81.85 ms/token / τ 2.055 (FACTS.md:12,14,15); target 41.0 ms/token (FACTS.md:32).
The calibrated frame puts **all** GPU+host work in G = 32.73 ms/cycle and shows that even hiding all
of it (h=1) yields only **14.7 tok/s** (FACTS.md:131-134,138). @15 GB the whole GPU bucket is 41.03
ms/cycle, dominated by MoE 16.68 and dense GGUF 15.22 (FACTS.md:42-47). **No L25 change can reach
24.4**; the lens is at best a small stackable remainder. My job was therefore to look for any
half-built / flag-gated / 15-GB-tuned GPU mechanism still left unharvested.

## 2. Archaeology findings — every GPU speed toggle in the source is already dead

| mechanism (source) | state in shipped config | verdict + number |
|---|---|---|
| `SPLASH_MOE_TILE=nm` NonMma decode kernels — `runtime/ops/MoE.hpp:268-271,339-347`; whole-model gate `QwenTarget.cpp:212-243` | default-off; whole-model-or-none; formats DO match this IQ3_S model (`MoE.hpp:288`) | KILL: 0–23% slower with shared expert; +3.2% variant fails greedy identity (drift 4.98 vs 0.11) — `w0-F8e-b.md:61`, `w0-F8e-c.md:157-160` |
| `SPLASH_MOE_TILE=c128/b2/b2_c128` — `MoE.hpp:277-280` | off | KILL: +0.4 / −1.7 / −2.5%, inside spread — `w0-F8e-b.md:60` |
| `SPLASH_MOE_TILE=register` auto-path for >10-core Apple9 — `MoE.hpp:352-355` | overridden by shipped `SPLASH_MOE_TILE=staged` (FACTS.md:10) | KILL: Q2_0 down, K=640 not divisible by 256, whole model rejected — `w0-F8e-c.md:146`. No changed condition. |
| `SPLASH_MOE_COLUMN_TILE`, `SPLASH_APPLE9_REGISTER`, `SPLASH_MOE_LOAD_ROWFAST` | off | KILL: inexact (drift 1.44) / noise / −0.03 tok/s — `w0-F8e-b.md:63,64`, `w0-F8e-c.md:171,172,176` |
| decode-linear family tuning in `runtime/ops/LinearGguf.cpp:389-437`: `spreadsStagedDecode` (4–10% on 20-core **M5** Pro), `sixteenRowLane` (7–9% on 20-core M5 Pro), `apple10Registers`, `oneGateUpPassDecode` | **all Apple10-only**: `spreadsStagedDecode` = `Apple10 && cores>=16` (`LinearGguf.cpp:165-166`), `sixteenRowLane` = `Apple10 && ...` (`:450`). M4 Pro is **Apple9** (`Linear.hpp:232-238`: family 9 = M3/M4) | Not applicable, not merely off. Source says Apple9 "gain nothing, lockstep as fast or faster" (`:407-408`). Re-proposing on M4 Pro would be a category error. |
| dense q8_0/q6k rewrite + dispatch fusion | n/a | KILL: isolated q80 already 182–240 GB/s; fusion 0.041 ms/cycle — FACTS.md:119-120, `w0-F8e-b.md:59` |
| expert-repack dispatch elimination (2.59 ms/cycle bucket) | n/a | KILL: ≤2.28% of fused cycle — `w0-F8e-c.md:138` |
| GPU-side overlap of fixed work with SSD wait (the only family with real leverage, h) | shipped `SPLASH_EXPERT_EXECUTION=overlap` already on | KILL: headroom 2.7–4.2% < 5% gate; overlap 11.330 vs full 11.331 tok/s — `w0-F8e-a.md:38` |

**Conclusion of the survey: there is no unharvested GPU speed toggle in this tree.**

## 3. One genuine archaeology find (an enabler, not a tok/s gain)

### IDEA Close the missing 10.7 GB per-op GPU ledger with the already-built `SPLASH_GPU_OP_TIMES`
- lens / stance: L25 / archaeologist.
- mechanism: `runtime/metal/MetalBackend.mm:1427-1475` implements a complete, **flag-gated-off**
  per-op GPU timer: `SPLASH_GPU_LABELS` splits a command into one labelled compute encoder per
  pipeline run; `SPLASH_GPU_OP_TIMES=1` samples GPU timestamps at each encoder boundary with no CPU
  wait and no extra command buffers, and prints `ms_per_cycle`, `dispatches_per_cycle`, `weight_MB`,
  **measured GB/s**, and `x_over_floor@273 GB/s` per op (`:1449,1455-1458`), dumping to
  `SPLASH_GPU_OP_TIMES_FILE` even on SIGTERM (`:1481-1502`). `SPLASH_GPU_OP_REPEAT=<substr>`
  (`:1515-1521,1720`) re-encodes one matching dispatch a second time to price a single kernel.
  Neither flag is in the shipped ENGINE_ENV (FACTS.md:10; `work/w0/w0-F1-a.md:23`), so they have
  never contributed to a published measurement. This is the exact tool FACTS.md:48 asks for:
  "No per-bucket ledger exists at 10.7 GB (NOT FOUND); 70 T1/T8 never finished."
- exact because: read-only diagnostics; no kernel, dispatch order, or numeric path changes. The
  hot path pays one branch on a static bool (`:1427-1428`).
- memory delta: 0 MB (no new buffers; only an unordered_map of per-op entries in host memory).
- gain arithmetic: **0 tok/s directly (MEASURED tool, zero speed effect).** Its value is that it
  replaces the assumption in FACTS.md:131 with data: it reports the real `GB/s` and
  `x_over_floor@273GB/s` of each kernel at 10.7 GB. Upper bound on what it could reveal: even if
  every GPU kernel were free, h=1 still caps the lens at 14.7 tok/s (FACTS.md:138, DERIVED), so any
  kernel it exposes is worth <+20% and cannot approach 24.4. Treat any single kernel <2 ms/cycle
  (router 0.92, attention 1.01, GDN 1.11, hc 1.55, float proj 0.86 @15 GB — FACTS.md:43-47) as a
  non-finding even at infinite speed.
- dead-list check: closest dead item is `gpu-step-diet` / R19 (FACTS.md:119-120, `w0-F8e-b.md:58-59`),
  which priced kernels via a *profiler contaminated by contention* — the "118 GB/s" was an artifact
  (R19 microbench: 182–240 GB/s). Changed condition: this flag measures GB/s from **GPU timestamps
  inside a normal cycle**, not from per-dispatch CPU timestamps, and has never been run at the
  10.7 GB config. It does not re-propose a speed idea.
- cheapest offline test: **none exists without the model** — this is a runtime diagnostic. The
  cheapest honest test is one short guarded decode run at `--expert-memory 4950M` with
  `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_OP_TIMES_FILE=...` in the implementation phase; because it is a
  pure observer, a same-seed greedy identity run suffices to prove no output change. Flag this as a
  *measurement task for the coordinator*, not a candidate stage for R8.
- confidence: **high** that it runs (code is complete, defaults off, SIGTERM-safe); **low** that it
  finds any kernel worth changing, given §2.

## 4. Why there is no second (speed) idea

Greedy identity is the binding constraint on every remaining GPU lever: MoE tile family changes
make a row's result depend on its tile and on how many rows share it, so even the one *speed-positive*
variant (`nm` + shared-on-Register, +3.2%) drifts 4.98 vs a 0.11 waiver (`MoE.hpp:270-271`,
`w0-F8e-c.md:159`). The dense side is already at 67–88% of peak (R19). The only family with real
leverage — hiding fixed GPU work under SSD reads — is already shipped as `SPLASH_EXPERT_EXECUTION=overlap`
and measured flat (`w0-F8e-a.md:38`). The Apple10-only decode-linear tricks (`spread`, 16-row lane,
one-pass gate/up) do not apply to this Apple9 M4 Pro. And the whole lens is capped at ~14–15 tok/s
by both the calibrated frame and a 273 GB/s roofline (FACTS.md:138; see `w1-L25-phys.md:13-21`).

**Archaeologist verdict: zero speed ideas survive; one flag-gated measurement tool is worth running
once before the coordinator writes off L25 entirely.**
