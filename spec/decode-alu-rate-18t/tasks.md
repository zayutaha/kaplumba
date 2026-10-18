# Tasks: decode-rate (ALU) closure

Rule (AGENTS.md §3.3): update this file **immediately after each task** — status,
commit hash, and any divergence from the plan. `plan.md` §8 maps requirements to
tasks; `spec.md` §4 holds the acceptance numbers.

Status legend: `[ ]` open · `[~]` in flight · `[x]` done + committed · `[!]` blocked

---

## T1 — [ ] Restore and run the ALU instrument, on today's box

* **Files:** `crates/engine/examples/alu_boost.rs` (present in tree; verify against
  `33e8ead`), no product code.
* **Intent:** `spec/alu-boost/findings.md` Result 4's ceilings (fp32 119 G
  warp-instr/s; int 91 G after `bef63f89`) and Result 2's +5.2-9.5 % unroll are
  the numerical basis of every claim in `plan.md` §2-§3. They must reproduce on
  this box state before anything is ported.
* **Test:**
  ```sh
  cargo build --release -p kaplumba-engine --example alu_boost
  scripts/gpuq try -- ./target/release/examples/alu_boost
  ```
  Gates: (a) the transcription check of `decode_state_mcg` passes; (b)
  `arm_decode` vs `arm_decode_u4` reports `0 differ` over 2560 words; (c) the
  unroll ratio is **> 1.0 with a visible spread** (not a single reading); (d)
  `p2_int*`/`p2_fp*` arms are linear in chain count (the `bef63f89` sanity gate).
* **Failure means:** the instrument is stale → record, re-derive from
  `bef63f89`, and only then proceed. A ratio ≤ 1.0 kills R3-i.

## T2 — [ ] Re-measure the ALU-free bound at the production shape (R8)

* **Files:** the instrument above (add an ablation arm if absent), no product code.
* **Intent:** `spec/decode14-prefill100/FINDINGS.md` §0.2's **230.8 GB/s** bound
  predates T6 and T14k/T14l and it is the number that decides whether 18.0 tok/s
  is reachable at all (§1 of `spec.md`).
* **Test:** same dequant-removed ablation at 21504×5376 @ 3 bpw colmajor, with the
  shipping ring indexing, **interleaved** with the real arm, ≥5 pairs, medians and
  spread. Record: real GB/s, ablation GB/s, the ratio, and the implied
  short-context tok/s.
* **Failure means:** if ablation ≤ real, the arm is confounded (this is exactly
  the `_nod` anomaly) → say so, do not quote a bound.

## T3 — [ ] Per-code instruction inventory for the shipped kernels

* **Files:** `crates/kernels/src/linear_repacked.metal:59,79` (read), instrument.
* **Intent:** turn `9.375 instructions/code` into a *current* per-arm inventory
  for `extract_v_mcg_32` / `accumulate_mcg_32`, so each candidate reduction has a
  predicted saving before it is tried. The `plan.md` §3 recount (~8 ops/code)
  disagrees with 9.375 and the difference must be accounted for, not averaged.
* **Test:** op counts verified against the emitted MSL in the example (op counts
  are a property of the generator, per its header) + the measured code rate.
* **Failure means:** if the recount cannot be reconciled within 10 %, R3 has no
  predicted-value ordering and each arm is tried blind — record that.

## T4 — [ ] Port the 4-deep strided tile unroll to `colmajor_2col_sk2`

* **Files:** `crates/kernels/src/linear_repacked.metal:4127` (down/O kernel).
* **Intent:** unroll the k-loop an extra factor of two **without changing the
  per-lane tile order**, so the per-accumulator FMA sequence — and therefore the
  digest — is bit-identical by construction. Amortises loop/index arithmetic,
  which is part of the 9.375 instr/code.
* **Test, in this order:**
  1. `live_kernel_bit_exact.rs` (4 shapes incl. the `(1536,256)` probe) →
     `0 diff` at 21504×5376, 5376×21504, 4096×5376, 1536×256;
  2. `fused_bit_exact`, `qkv_bandwidth_bit_exact`, `o_proj_bandwidth_bit_exact`,
     `fused_down_quad_words`, `decode_matvec_golden` — digest unchanged;
  3. sabotage the unroll (swap two tiles' order) → the oracle **must** fail; record
     the failure text; revert;
  4. interleaved A/B vs the committed binary at the production shape (≥5 pairs),
     then end-to-end interleaved chat A/B at 256 tokens.
* **Port gate:** ≥ 2 % on the shape A/B *and* no oracle movement. Below 2 % the
  arm is noise here → record and stop.
* **Failure means:** revert the commit; R3-i is dead in this kernel (the probe's
  +5-9 % does not transfer).

## T5 — [ ] Extend the winning reduction to `fused3_2col` and `fused2_2col`

* **Files:** `linear_repacked.metal:1902` (sliding QKV), `:545`/`:771` (MLP).
* **Intent:** the same loop-shape change in the kernels that carry the other 69 %
  of the bytes (QKV 1754 MB + MLP 7813 MB per token).
* **Test:** T4's oracle set extended to these kernels (they already have
  `fused_bit_exact` / `qkv_bandwidth_bit_exact` coverage), sabotage gate, then
  interleaved end-to-end A/B.
* **Port gate:** as T4.

## T6 — [ ] Op-level reductions, one at a time, each bit-exact or rejected

* **Files:** `linear_repacked.metal:59,79` (shared by all consumers).
* **Intent:** R3-ii…R3-v. Candidates in predicted-value order (to be re-ordered by
  T3's inventory): loop-invariant hoisting of the per-lane `sh0`/`rsh0` terms;
  fewer ops between the magic multiply and the dot; folded mask/shift pairs;
  explicit bit-field extraction if the compiler is not already emitting it.
* **Test:** each candidate is a separate commit with the full oracle set, the
  sabotage gate, and an interleaved shape A/B. Candidates that are neutral are
  **recorded and reverted**, not kept "in case".
* **Failure means:** every candidate neutral → the loop-shape path (T4/T5) is the
  whole of R3; record and go to T7 with whatever T4/T5 won.

## T7 — [ ] End-to-end interleaved A/B on the kept binary

* **Files:** records only.
* **Intent:** R5/R7 — the number that matters, with its instrument named.
* **Test:**
  ```sh
  M=$HOME/.kaplumba/models/Gxma-repacked
  scripts/gpuq status
  # A B A B ... ≥5 pairs, 256 tokens, temp 0 and shipped default
  scripts/gpuq try -- ./target/release/kaplumba --model "$M" --prompt "$P" \
      --max-new-tokens 256 --temperature 0 --metrics
  # clock + attribution
  scripts/gpuq try -- env KAPLUMBA_DECODE_PROFILE=step   ... # span/wall
  scripts/gpuq try -- env KAPLUMBA_DECODE_PROFILE=kernel ... # per-phase own_ms
  scripts/gpuq try -- env KAPLUMBA_TRACE_GEMV=1          ... # which kernels ran
  ```
* **Failure means:** medians within the noise floor → the port is neutral; say so
  and revert rather than shipping a claim (this repo has paid for that mistake
  twice).

## T8 — [ ] Acceptance matrix + memory/swap checks

* **Files:** `spec/decode-alu-rate-18t/evidence/` (results), records.
* **Intent:** `spec.md` §4 — short/2k/4k × 256 generated tokens, greedy and
  sampled, byte-identical greedy output, zero swap growth, `phys_footprint` at
  1k/2k/8k prefill unchanged within noise.
* **Test:** as `spec/decode-18tps-sustained/evidence/t9_*` did it, same prompts
  (`evidence/prompt-2047.txt`, `prompt-4096.txt`), plus `/usr/bin/time -l` for the
  footprint (never `peak_resident_pages_bytes`).
* **Failure means:** a target in §4 missed → report the achieved number and the
  block, do not restate the target.

## T9 — [ ] Records and handover

* **Files:** `spec/decode-alu-rate-18t/implementation_notes.md`, this file,
  `spec/decode-18tps-sustained/tasks.md` (T9/T14 entries), `spec/decode-alu-fuse-18t`
  cross-reference.
* **Intent:** AGENTS.md §5 — decisions, divergences, numbers, dead ends, exact
  commands, and the negative results with their measurements.
* **Test:** a fresh session can reproduce every number from the notes alone.
