# Tasks: decode-rate (ALU) closure

Rule (AGENTS.md §3.3): update this file **immediately after each task** — status,
commit hash, and any divergence from the plan. `plan.md` §8 maps requirements to
tasks; `spec.md` §4 holds the acceptance numbers.

Status legend: `[ ]` open · `[~]` in flight · `[x]` done + committed · `[!]` blocked

---

## T1 — [x] Restore and run the ALU instrument, on today's box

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
* **RESULT (done, commit `f3e4277c`, `evidence/alu_boost-t1.txt`):** all gates
  passed — transcription verified, `arm_decode vs arm_decode_u4` **0 differ**.
  int pipe **91 G warp-instr/s**, fp **116.9-118.7 G**. `p2_mix`'s 14.3 G is a
  spill artifact and is **not** a ceiling. New, load-bearing caveat: the
  `extract`/`decode` arms build a **64-bit window** that the shipping kernel does
  not, so their −10 %/−3 % are not production numbers. See T3.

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

## T3 — [x] Per-code instruction inventory for the shipped kernels

* **Files:** `crates/kernels/src/linear_repacked.metal:59,79` (read), instrument.
* **Intent:** turn `9.375 instructions/code` into a *current* per-arm inventory
  for `extract_v_mcg_32` / `accumulate_mcg_32`, so each candidate reduction has a
  predicted saving before it is tried. The `plan.md` §3 recount (~8 ops/code)
  disagrees with 9.375 and the difference must be accounted for, not averaged.
* **Test:** op counts verified against the emitted MSL in the example (op counts
  are a property of the generator, per its header) + the measured code rate.
* **Failure means:** if the recount cannot be reconciled within 10 %, R3 has no
  predicted-value ordering and each arm is tried blind — record that.
* **RESULT (done, commit `6da5e97d`; `evidence/alu_boost-t3{b,c}-run{1,2,3}.txt`):**
  added `arm_x32_shift`, `arm_x32_bfe`, `arm_x32_decode` — the **shipping** 32-bit
  window form, which the pre-existing arms never used. Three interleaved runs,
  medians: `seq` 214.1, `ring1` 194.5, `x32_shift` 190.9, `x32_bfe` 190.8,
  `x32_decode` 170.2 GB/s. Therefore, in the shipping form:
  **extractions cost 1.9 % (already free), `extract_bits()` is neutral, and the
  decode step is the entire ALU cost at 10.8-12.5 %.**
  * This **retires R3-ii / R3-iii / R3-v as written** (they target the
    extraction). The only per-code instructions available are inside the
    mandated decode sequence, where bit-exactness leaves ~1 of ~6 ops per field.
  * Instrument warning, recorded because it nearly shipped a false claim: the
    first version of the two new arms never read their accumulator, so the
    compiler deleted the loop; both reported **1624 GB/s** and their mutual
    bit-exactness check passed trivially on identical constants. Only arithmetic
    caught it (710 G warp-instr/s implied against a 91 G ceiling).

## T4 — [!] Port the 4-deep strided tile unroll to `colmajor_2col_sk2` — FALSIFIED as written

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
* **FALSIFIED (2026-10-18, before any code was written).** The premise (+5-9 %)
  comes from `arm_decode` → `arm_decode_u4`, where `arm_decode` is ONE tile per
  lane per iteration. The shipping kernel already runs **4 tiles/lane/iteration**
  (`colmajor_2col_sk2:4191`, two trips of two tiles into `_a`/`_b` accumulator
  sets) — i.e. it is at the probe's `arm_decode4` shape, so the honest arm is
  `arm_decode4` 163.3 → `arm_decode8` 164.5 = **+0.7 %**, below its own gate.
  The unroll axis is spent; porting it would add risk for a number this probe
  says is inside the drift. Do **not** spend a product commit on it.
  (T14k/T14l already landed the bit-exact strided-unroll port and measured chat
  A/B neutral, 15.29/15.30/15.29 — consistent with this.)
* **Failure means:** revert the commit; R3-i is dead in this kernel (the probe's
  +5-9 % does not transfer).

## T5 — [!] Extend the winning reduction to `fused3_2col` and `fused2_2col` — blocked on T4 (no winner exists)

* **Files:** `linear_repacked.metal:1902` (sliding QKV), `:545`/`:771` (MLP).
* **Intent:** the same loop-shape change in the kernels that carry the other 69 %
  of the bytes (QKV 1754 MB + MLP 7813 MB per token).
* **Test:** T4's oracle set extended to these kernels (they already have
  `fused_bit_exact` / `qkv_bandwidth_bit_exact` coverage), sabotage gate, then
  interleaved end-to-end A/B.
* **Port gate:** as T4.

## T6 — [~] Op-level reductions, re-scoped by T3: the DECODE step only

* **Files:** `linear_repacked.metal:59,79` (shared by all consumers).
* **Intent:** R3-ii…R3-v. Candidates in predicted-value order (to be re-ordered by
  T3's inventory): loop-invariant hoisting of the per-lane `sh0`/`rsh0` terms;
  fewer ops between the magic multiply and the dot; folded mask/shift pairs;
  explicit bit-field extraction if the compiler is not already emitting it.
* **RE-SCOPED (T3, 2026-10-18):** the extraction candidates are measured dead
  (1.9 % off a load-only arm; `extract_bits` neutral). The only budget left is
  inside the **decode** sequence (`v*M`, `lop3`, `as_type<half2>`, `h.x+h.y`,
  `float()`, `acc +=`), where bit-exactness fixes the half add and the f32
  association. Realistic available saving: **~1 of ~6 ops per field**, worth
  ~2-4 % of the matvec slice ⇒ **≤ +0.3-0.6 tok/s**. Gate unchanged: full oracle
  set at 0 diff, sabotage check, interleaved shape A/B ≥ 2 % or record+revert.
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

---

## T10 — [ ] Software-pipelined prefetch of the next iteration's words

* **Files:** `crates/kernels/src/linear_repacked.metal` (the k-loops of
  `colmajor_2col_sk2`, then `fused3_2col`, `fused2_2col`).
* **Intent:** the only structural gap still unexplained by measurement. In the
  probe's own footprint, the coalesced arm (which carries **8 independent loads
  in flight**) runs at 214.1 GB/s while every ring arm sits at 190.9-195.8, even
  when the ring arm issues *one* load per tile. Since the unique bytes per tile
  are identical, the gap is not DRAM traffic and not load count — the remaining
  candidate is **load ILP / latency**. Production runs 2 loads per tile per lane
  with no lookahead; issuing the *next* iteration's 8 words early (registers
  held across the iteration boundary, arithmetic order untouched) is bit-exact by
  construction.
* **Test:** shape A/B first (`perf_probe_head_vs_layers` tight arms: 0.2168 ms is
  the stable one), then the full oracle set, then the sabotage check, then chat
  A/B. Prefetch must not extend any accumulator's live range — if the compiler
  spills, this arm is dead and must be recorded as such.
* **Gate:** ≥ 2 % on the tight shape arm. The upside is bounded by
  (214.1 − 190.9)/190.9 = **+12 %**, which is exactly what a perfect pattern
  recovery would be worth — and that is the *only* lever left that is not a
  quality trade.
* **Failure means:** neutral or slower ⇒ record with numbers, revert, and go to
  T11. Do **not** keep it "in case".

## T11 — [ ] Decision point: report the ceiling and the options

* **Files:** records only; a message to the user.
* **Intent:** the spec's target was written on the assumption that the ALU was
  ~15 % and reachable. T3 measured the ALU at 10.8-12.5 % and showed it is the
  mandated decode sequence, so **bit-exact op reduction tops out at ~17.4 tok/s
  short-context** (12.0552 GB / 230.8 GB/s + 4.4 ms), and even perfect pattern
  recovery (T10) adds +12 % on top of that only if it lands.
* **Test:** present (a) measured today's numbers, (b) the ceiling arithmetic,
  (c) the three options — implement T10 (+12 % upside, bit-exact, no quality
  trade), accept ~15.3-16.0 and close the spec, or lift a standing constraint
  (bpw: 2.75 ⇒ 17.2, 2.5 ⇒ 18.7 tok/s, quality-gated).
* **Failure means:** — (this task cannot fail; it is a decision owed to the user).
