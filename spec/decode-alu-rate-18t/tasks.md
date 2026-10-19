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

## T2 — [x] Re-measure the ALU-free bound at the production shape (R8)

* **Files:** a Rust model-free Metal probe example and its evidence; no shipping
  kernel or generator changes.
* **Intent:** `spec/decode14-prefill100/FINDINGS.md` §0.2's **230.8 GB/s** bound
  predates T6 and T14k/T14l and it is the number that decides whether 18.0 tok/s
  is reachable at all (§1 of `spec.md`).
* **T2-A — [x] Implement a source-extracted production-shaped probe** (commit
  `035b0a46`). Compile
  the checked-in `linear_gemv_ishizuki_k3_colmajor_2col_sk2` body verbatim and a
  renamed sibling with only MCG dequant arithmetic removed. Pin the markers and
  exact replacement counts; retain packed extraction, dot/accumulator shape,
  production ring/quad load map, split-K, and grid. Model-free build test plus a
  fail-first source/replacement guard. No full model load.
* **T2-B — [x] Measure the matched arms** (commit `6fad5354`). At 21504×5376,
  3 bpw colmajor, shipping
  ring/index schedule and grid, use the checkpoint's actual `down_proj` packed
  bytes (replicated into distinct buffers only for cache eviction), interleave
  ≥5 pairs with order balanced and identical weights/offsets per pair. Record both
  medians, spreads, ratio, and implied short-context tok/s. Check liveness and
  reject any result above the measured physical ceiling. The synthetic-data
  18-pair result is preliminary only (`evidence/t2-production-shaped-screen.txt`);
  it was followed by two warmed 18-pair runs using real checkpoint bytes.
* **Result:** source-extracted production replica matches the shipping library
  bit-for-bit over 10,752 outputs. Across two actual-weight runs, production was
  140.6/144.1 GB/s and the no-dequant sibling 154.8/162.4 GB/s; paired median
  time ratios were 0.906x/0.913x. The 230.8 GB/s prior bound did not reproduce;
  removing this kernel's MCG decode yielded ~9% in this shape, not an 18 tok/s
  result. Do not extrapolate this one shape as model-wide throughput.
  Full data and caveats: `evidence/t2-production-shaped-screen.txt` and
  implementation notes Session block 9. T2-A source/fail-first commit:
  `035b0a46`.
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
  * **Regime caveat (added with T12):** these arms carry 1 load/lane/tile over a
    256 MiB footprint and are therefore **load-bound**; the extraction being free
    *in them* does not transfer to production, where the same bytes move at
    199.7-205 GB/s (above every ring arm) and the kernel is closer to
    issue-bound. T6-A is the production test of exactly this.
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

## T6 — [x] Op-level reductions screened: no exact decode win found

* **Files:** `linear_repacked.metal:59,79` (shared by all consumers).
* **Intent:** R3-ii…R3-v. Candidates in predicted-value order (to be re-ordered by
  T3's inventory): loop-invariant hoisting of the per-lane `sh0`/`rsh0` terms;
  fewer ops between the magic multiply and the dot; folded mask/shift pairs;
  explicit bit-field extraction if the compiler is not already emitting it;
  T6-G tests the final pure-decode instruction-scheduling candidate.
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

* **RESULT A — spelling change `extract_bits`, implemented; bit-exact proven;
  perf A/B VOID on box state.**
  `linear_repacked.metal`: the six in-`A_hi` fields in the three fast-path helpers
  (`extract_v_mcg_32` ×2, `accumulate_mcg_32`) are now `extract_bits(A_hi, k, 16u)`
  — bit-for-bit `(A_hi >> k) & 0xffff` for `k + 16 ≤ 32`; the two cross-boundary
  fields keep the funnel form; the scalar reference path is left untouched so the
  oracle stays discriminating.
  * Oracles: `live_kernel_bit_exact` **0/5376 diff on all six `down_proj` dispatch
    shapes** plus `gate_proj`/`o_proj` (`evidence/extract-bits-oracle.txt`);
    `fused_bit_exact` **13 passed** (`evidence/extract-bits-oracle-fused.txt`).
  * **Sabotage proof (AGENTS.md §3.4):** one offset changed (`16u → 18u`) in
    `accumulate_mcg_32` and in the `v[8]` overload ⇒
    `live_kernel_contiguous4…` **FAILED**, `fused2_*`/`fused3_*` **FAILED**
    (`evidence/extract-bits-sabotage-{live,fused}.txt`). Caught in the act: the
    first sabotage used `sed '0,/re/'`, a **GNU address form BSD `sed` silently
    ignores** — it exited 0, changed nothing, and the pass was vacuous.
  * **A/B initially void; later recovered and neutral.** Identical command and binary read
    `0.2158/0.2169 ms` (199.8 GB/s) before and **0.447-0.477 ms** (93.7-96.9 GB/s)
    after, for *both* pre- and post-change binaries, with the 6 bpw control arm
    down in proportion (100.8 → 71.1 GB/s); no stray process, no thermal warning,
    6.4 GiB unused. A later recovered-window comparison measured the rebuilt
    binary at 15.592-15.673 tok/s against the pre-change 15.674 baseline; neutral
    within noise, consistent with `x32_shift` 190.9 vs `x32_bfe` 190.8 GB/s.
    The spelling remains bit-exact but is not a speed win (implementation notes
    §Session block 2).

### T6-B — [x] Measure component-width lowering for the MCG integer multiply

* **Commit:** `95598369`.

* **Files:** `crates/engine/examples/alu_boost.rs`; production kernel only if the
  model-free arm clears the gate; implementation notes.
* **Intent:** Copilot round 4 proposed forcing the exact uint32 multiply/mask/XOR
  into two independent `uint2` operations, testing whether Metal lowers the
  shipping `uint4` expression less efficiently. The six 32-bit products,
  masks, XORs, binary16 adds/conversions, and fp32 accumulation order must be
  identical. This changes lowering shape only; no packed-data or load changes.
* **Test:** Add matched `uint4` and `uint2×2` shipping-window arms. First compare
  every output lane word bit-for-bit over the probe's full input; then run ≥9
  interleaved rounds. Require a repeatable ≥2% improvement and no timing above
  the instrument's physical ceiling. Only then port the spelling and run the
  complete current oracle set with a sabotage check.
* **Failure means:** If equality fails, reject immediately. If timing is neutral
  or slower, record the measured lowering and close this candidate without a
  production edit.
* **Result:** The model-free 256 MiB probe matched all 81,920 lane words. Nine
  interleaved rounds measured `uint4` at 164.4 GB/s (1.633 ms, 1.552-1.779)
  and `uint2×2` at 163.6 GB/s (1.640 ms, 1.548-1.704), a 0.5% median regression
  with overlapping ranges. Candidate rejected; production kernel unchanged.
  Evidence: `evidence/t6b-u2-lowering.txt`. Release example build succeeded.

### T6-C — [x] Compare equivalent float4 construction forms around dot

* **Commit:** `4f1f47ad`.

* **Files:** `crates/engine/examples/alu_boost.rs`, evidence and handover records.
* **Intent:** Test whether explicitly spelling the four dot operands as scalar
  components improves Metal lowering over the shipping nested `float2` to
  `float4` construction, without changing any input value or dot order.
* **Test/result:** Release example built; model-free 256 MiB probe matched all
  81,920 output lane words. Nine interleaved rounds measured nested construction
  at 163.9 GB/s (1.638 ms, 1.585-1.746) and scalar construction at 163.3 GB/s
  (1.644 ms, 1.577-1.673), 0.4% slower with overlapping ranges. The sequence's
  coalesced control drifted 9.3%; result is a negative screen, no production
  change or model A/B. Evidence: `evidence/t6c-dot-construction.txt`.

### T6-D — [x] Screen exact constant-multiply algebra with Copilot

* **Commit:** `b76eb613`.
* **Files:** `evidence/copilot-round5.txt`, implementation notes, this checklist.
* **Intent/result:** Copilot found no credible table-free identity that removes
  the `0xCBAC1FED` multiply while producing both retained output fields. Low-field
  shift/subtract needs more full-rate operations and leaves the high-field
  multiply/carry; split-constant and `mulhi` forms retain multiplier work; rolling
  products were already rejected. No source change or benchmark was warranted.
* **T6 disposition so far:** `extract_bits` is bit-exact but neutral; T6-B and
  T6-C are exact but slower within noise; T6-D found no viable constant-multiply
  algebra. T6-E's final-float identity gate reported 81,821 differing words.
  T6-F confirmed raw states, post-MCG words, and binary16 sums match; the full
  kernel's fp32 output still differs, so the candidate fails the absolute
  bit-exact gate. T6-G passed bit identity but had a 1.046x paired median time
  ratio (slower). Copilot round 8 found no distinct, credible ≥2% exact
  pure-decode candidate remaining. No candidate cleared the 2% gate. R3's ≥15%
  issue-reduction target remains unmet.

### T6-E — [x] Reject shared cross-boundary state funnel (commit `57e99054`)

* **Files:** `crates/engine/examples/alu_boost.rs`, evidence, implementation notes.
* **Intent:** screen Copilot's exact identity
  `B5=(A_hi<<5)|(A_lo>>27)`, `state_-5=B5&0xffff`,
  `state_-2=(B5>>3)&0xffff`. This may remove one funnel construction while
  preserving both MCG input states. No production kernel or load/index schedule
  changes in this task.
* **Test/result:** release example built. The GPU identity gate compared 81,920
  output lane words and reported **81,821 differ** from `arm_x32_decode`; the
  probe aborted before timing. Candidate rejected at the first gate; sabotage
  and timing were correctly not run. CPU-side randomized identity checks are
  not a substitute for this failed shipping-shape gate. T6-F found exact raw
  fields, post-MCG values, and half2 sums; nevertheless full final float words
  differ, so the candidate is not shippable. Evidence:
  `evidence/t6e-cross-funnel.txt`. No product kernel changed.

### T6-F — [x] Isolate T6-E raw field equality (commit `18196921`)

* **Files:** `crates/engine/examples/alu_boost.rs`, evidence, implementation notes.
* **Intent:** distinguish a real raw-state mismatch from an error in the full
  float-probe comparison. Compare `A_hi`, `A_lo`, `B5`, original `f_-2/f_-5`,
  and shared `f_-2/f_-5` directly for the same packed inputs and lane mapping,
  before MCG multiplication, half2 adds, or floating accumulation.
* **Test:** build matched Metal diagnostic arms, dispatch through
  `scripts/gpuq try`, and require exact raw `uint32` equality for every lane.
  If raw fields match, locate any later divergence at MCG output; if they do
  not, report the first lane and component. Do not time or port until this gate
  passes; remove the temporary diagnostic after recording the result.
* **Result:** all 81,920 lane records matched the CPU shipping-map reference for
  `A_hi`, `A_lo`, `B5`, and original/shared `f_-2/f_-5`. Both post-MCG `uint4`
  values and half2-sum bit patterns also matched between original/shared forms.
  The full-kernel comparison still had 81,821 differing final float words
  (first: baseline `0x43b5ce58`, candidate `0x43b5cb60`), so divergence is after
  the half2 sums in the long fp32 accumulation path; its exact compiler-level
  cause was not isolated. No timing was run. Diagnostic code was removed.
  Evidence: `evidence/t6e-cross-funnel.txt`.

### T6-G — [x] Predecode independent c1 integer work (commit `67a3a325`)

* **Files:** `crates/engine/examples/alu_boost.rs`, evidence, implementation notes;
  production `linear_repacked.metal` only if every gate clears.
* **Intent:** test Copilot round 7's pure-decode scheduling candidate. Compute
  c1 field extraction and its original four-value uint MCG decode after c0's
  integer decode, but before c0's unchanged half2 additions and `acc_lo`
  update. Leave c1 bitcasts/adds and `acc_hi` after `acc_lo`; do not share
  fields, alter any value, move memory, or change accumulation order.
* **Test:** first compare all 81,920 final lane words to the shipping arm; break
  the candidate field shift and verify the gate fails with a diagnosable message
  (AGENTS.md §3.4). Then run ≥9 interleaved rounds on the 256 MiB model-free
  probe. Require ≥2% repeatable improvement with spread reported; otherwise
  remove the candidate. No product edit before identity + sabotage + timing.
* **Failure means:** any output-word mismatch rejects; exact but neutral/slower
  results close this scheduling axis without a product edit.
* **Result:** baseline and candidate matched all 81,920 output lane words.
  Sabotage (`A_hi >> 4` → `>> 5` in candidate c1) made the same gate fail with
  81,920 differences and a named assertion; restored and rechecked successfully.
  Nine interleaved timing rounds measured baseline median 1.571 ms
  (1.528–1.659), candidate 1.682 ms (1.545–1.724); paired candidate/baseline
  time ratios were `1.046, 1.096, 1.084, 0.988, 1.017, 0.977, 1.019, 1.099,
  1.072`, median **1.046x**. The sequence control drifted 10.1%; no repeatable
  win cleared the 2% gate. Candidate removed; no product kernel changed.
  Evidence: `evidence/t6g-predecode-c1.txt`.

### T6-H — [x] Final pure-decode candidate audit (commit `2248a82a`)

* **Files:** `evidence/copilot-round8.txt`, implementation notes, this checklist.
* **Intent/result:** ask Copilot for a distinct exact MCG transform not already
  screened. It found no credible ≥2% candidate; an explicit partial-product
  multiply would expand arithmetic and is expected to lose. No source probe or
  benchmark warranted. T6's current pure-decode search is closed with R3's
  ≥15% target unmet. Evidence: `evidence/copilot-round8.txt`.

## T7 — [!] End-to-end interleaved A/B on the kept binary (GPU memory gate)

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
* **Current blocker (refreshed 2026-10-19):** `scripts/gpuq status` reports 1.4 GiB
  top-unused and 1758 MiB swap, below AGENTS.md §10's 14 GiB full-model-load
  gate. Do not load the model. Existing single-run snapshots in
  `spec/decode-18tps-sustained/evidence/` (14.594 short, 13.902 at 2k, 13.663
  at 4k) are not T7's interleaved A/B and do not satisfy this task. Reopen when
  `gpuq status` reports at least 14 GiB top-unused.

## T8 — [!] Acceptance matrix + memory/swap checks (GPU memory gate)

* **Files:** `spec/decode-alu-rate-18t/evidence/` (results), records.
* **Intent:** `spec.md` §4 — short/2k/4k × 256 generated tokens, greedy and
  sampled, byte-identical greedy output, zero swap growth, `phys_footprint` at
  1k/2k/8k prefill unchanged within noise.
* **Test:** as `spec/decode-18tps-sustained/evidence/t9_*` did it, same prompts
  (`evidence/prompt-2047.txt`, `prompt-4096.txt`), plus `/usr/bin/time -l` for the
  footprint (never `peak_resident_pages_bytes`).
* **Failure means:** a target in §4 missed → report the achieved number and the
  block, do not restate the target.
* **Current blocker (refreshed 2026-10-19):** same full-model memory gate as T7; no model
  load or memory/quality acceptance claim is safe at 1.4 GiB top-unused. The
  cited 2k/4k files are single-run snapshots, and the 4k run stopped at EOS after
  160 tokens; neither is an acceptance matrix. Reopen with T7 when at least 14
  GiB top-unused is available.

## T9 — [ ] Records and handover

* **Files:** `spec/decode-alu-rate-18t/implementation_notes.md`, this file,
  `spec/decode-18tps-sustained/tasks.md` (T9/T14 entries), `spec/decode-alu-fuse-18t`
  cross-reference.
* **Intent:** AGENTS.md §5 — decisions, divergences, numbers, dead ends, exact
  commands, and the negative results with their measurements.
* **Test:** a fresh session can reproduce every number from the notes alone.

---

## T10 — [!] Software-pipelined prefetch of the next iteration's words — REJECTED BY USER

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
* **REJECTED BY USER (2026-10-18):** "NO NO NO NO NO PATTERN THING". The
  directive is **pure decode only** — no load-pattern, no prefetch, no memory-side
  restructuring. This task is closed, not deferred. Its measurement (ring 194.5 vs
  coalesced 214.1 GB/s) stays in the notes as a *bound*, not as a plan.

## T11 — [x] Report current evidence, ceiling uncertainty, and required direction (commit `cab19eab`)

* **Files:** records only; a message to the user.
* **Intent/result:** T6's pure-decode screens are closed with no exact ≥2% win;
  T2's actual-weight, one-matrix probe measured a 0.91x median no-dequant time
  ratio but did not establish model-wide tok/s. The old 230.8 GB/s ALU-free
  figure did not reproduce in that probe, so the 17.7 tok/s arithmetic is a
  historical estimate, not today's verified ceiling. T7/T8 remain blocked by
  the current model-load memory gate. The 18 tok/s goal is not achieved.
* **Direction needed:** (1) keep 3 bpw, bit-exact, and no-pattern constraints,
  in which case no measured remaining T6 candidate reaches 18; (2) explicitly
  reverse the T10 pattern/prefetch rejection; or (3) authorize a new quality-
  gated bpw/format spec. T10 and bpw changes are not authorized by this record.
* **Evidence:** `evidence/t11-current-state.txt`; task status, memory gate, and
  unverified single-run snapshots recorded there.

---

## T12 — [x] Price the multiplier pipe: it is 1/3 rate

* **Files:** `crates/engine/examples/alu_boost.rs` — `p2_kind` gained a `mode`
  selector (0 shipped 3-op chain, 1 multiply only, 2 int add only, 3 mask+xor
  only) and four arms: `p2_mul16`, `p2_mul32`, `p2_add16`, `p2_ax16`; name/chain/
  op-count tables updated.
* **Intent:** T3 established that "the decode step is the entire ALU cost" without
  saying *which* instruction dominates it, and `spec/decode14-prefill100` §15.2's
  "9.375 instructions/code at ~92 %" implicitly prices every int op equally.
  `v * 0xCBAC1FED` is the only expensive-looking op in the decode.
* **RESULT (medians of 2 interleaved runs, G warp-instr/s, 32 lanes;
  `evidence/alu_boost-t4-mul-run{1,2}.txt`):** int add **102.4-102.8**;
  mask+xor **108.5-110.1**; **multiply 29.8-30.7** (flat 16 → 32 chains ⇒
  throughput, not latency); mul+mask+xor 90.8-91.4 — which is exactly the
  mul-limited prediction for that arm.
  ⇒ the integer multiplier costs **~3.4 add/and/xor instructions** (0.96 T vs
  3.3 T lane-ops/s). Per 8-code call the decode is ~8 muls (≈ 27 int-op
  equivalents) + 16 mask/xor + 6-12 extraction + 4 window, so the multiply is
  **~45 % of the decode's pipe time**; the decode is ~11 % of the step.
* **Consequence:** a value-identical, multiply-free decode is worth **~5 %**
  (15.67 → ~16.5 tok/s) — it does not reach 18.0. Copilot round 1's rank-1
  "rolling product" is rejected on this measurement: it trades one 1/3-rate
  multiply for a 64-bit subtract/shift/add plus two `C*r`-ish terms.

## T13 — [x] Copilot consultation rounds 1-2 (user directive 2026-10-18)

* **Files:** `copilot-round{1,2}.md` (briefs), `evidence/copilot-round{1,2}.txt`
  (raw answers). Invocation: `copilot -p "$(cat <brief>)"`.
* **Intent:** "keep discussing with copilot iterating over and over until you guys
  come up with something", restricted to **pure decode** — no pattern/prefetch/
  load restructuring, no tables, no speculation, bit-exact.
* **Round 1:** ranked rolling-product recurrence (1), constant-multiply strength
  reduction (2), lane-class specialisation (3), scheduling/registers (4).
  Rank 1 → rejected by T12. Rank 3 → see the constraint below.
* **Round 2:** instruction-count floor **~57 per 8-code call vs the shipped ~64**;
  the removable budget is precisely the extraction (6 `bfe` for the in-`A_hi`
  fields + up to 6 ops on the two cross-boundary fields). In-`A_hi` half
  implemented as T6-A. It also confirmed no arithmetic sharing exists across the
  eight products and that the two `dot` calls cannot be merged bit-exactly.
* **Constraint found while applying round 2:** the cross-boundary win requires the
  lane's `sh0` as a compile-time constant, but
  `sh0 = (24·lane + 755) mod 32` takes all four values {19, 11, 3, 27} **inside
  every warp** (`lane % 4`), and each lane's tiles/accumulators are pinned by the
  bit-exact reduction order — so a per-class `switch` diverges 4 ways and a
  kernel-variant split cannot separate the classes. The cross-boundary half of
  round 2 is **not implementable bit-exactly** without a branchless select that
  costs what it saves.

## T14 — [!] Fuse the small per-layer dispatches — FALSIFIED AS WRITTEN (2026-10-18)

**Result, commit `cf51f602`:** (a) the premise's 481 is a *stamp* count, not a
dispatch count — a decode step issues **707 dispatches** (`KAPLUMBA_COUNT_BUFFERS=1`);
(b) NO bit-exact fold of either op into its producer exists (structurally: the
producer grid is split-K2 — two threadgroups per 16 outputs — and both ops carry a
*grid-wide* RMS reduction with a frozen order; a single dispatch would need a grid
barrier twice) so both folds are **skipped, not approximated**, per the task's rule 3;
(c) the axis' ceiling, measured by ablating both roles entirely — **work included** —
is **+0.235 tok/s = 0.95 ms/step**, not 3.0-3.7 ms: 256-token interleaved A/B,
baseline median 15.602 (15.594/15.602/15.623) vs ablated median 15.837
(15.831/15.837/15.847); a second window of 3 pairs repeated it (+0.243), so
**6 pairs total: 15.592 → 15.829, +0.238 tok/s = 0.98 ms/step, the win visible in
every pair**. Best possible perfect-fold outcome 15.59 → ~15.83: the
16.0 gate and the 16.4-16.8 goal are unreachable on this axis. Controls in the
same window: `KAPLUMBA_ABLATE=o_proj_gemv` **+1.839** (T5.12: +1.85),
`=input_transform` **+0.035** (T5.10: +0.031), `=post_attn_pre_ffn` **0.000**
(that standalone op is not in the shipping path; its branch is skipped by
`gate_up_share_input_signs`). Evidence: `evidence/t14-ablation-ceiling.txt`,
`evidence/t14-{dispatch-count-shipping,dispatch-count-profiled,abl-*}.txt`.
No product change ⇒ no oracle movement to prove.

### T14 original text (kept for the record)

* **Files:** `crates/engine/src/model.rs` (encode path), `crates/kernels/src/linear_repacked.metal`
  (epilogues of `fused2_2col` / `fused3_2col` / `colmajor_2col_sk2` / attention).
* **Intent:** R6-ish, but on the *launch* axis the spec never covered. Measured with
  `KAPLUMBA_DECODE_PROFILE=kernel` on 32 recorded decode steps
  (`evidence/dp-kernel-dispatch-count.txt`): the step issues **481 dispatches**
  (8.0 per layer) — 60 gate_up, 60 down, 50 qkv, 60 o_proj, 60 attention,
  10 qk_proj, 60 `kv_norm_rope_cache`, 60 `post_ffn_out`,
  60 `post_attn_pre_ffn_dual_transform`, 1 head. Two of them are elementwise
  (`post_ffn_out` 1.02 ms/step, `post_attn_pre_ffn_dual_transform` 1.02 ms/step)
  = 34 µs per layer for ≤ 0.1 µs of bandwidth work, i.e. **850x their own bound**.
* **Test, in order:** (1) read the two encodes and the kernels' epilogues; fold each
  elementwise op into the epilogue of the dispatch that produces its input —
  bit-exact by construction only if the arithmetic order is untouched (argued per
  op, not assumed); (2) `decode_matvec_golden` + `live_kernel_bit_exact` +
  `fused_bit_exact` at 0 diff; (3) sabotage the fold (swap two operands) → oracle
  must fail; (4) interleaved chat A/B ≥ 256 tokens, ≥ 5 pairs, medians + spread.
* **Gate:** ≥ 2 % on the chat A/B, **and the A/B must be run on a healthy box**
  (see T6-A: the box lost ~2x during this session — `decode_tok_s` 15.674 → 13.475,
  span 63.08 → 71.09 ms/step — so interleave and compare medians only).
* **Ceiling:** the two fused-away kernels (2.04 ms) + the pure launch cost of the
  remaining dispatches (481 × ~3.4 µs ≈ 1.6 ms) bound this axis at ~5-6 % of the
  step (~16.5 tok/s), and only if the bubbles are launch-bound rather than
  dependency-bound. If the A/B is flat, the 34 µs is dependency/pipeline drain and
  the axis is closed — record it either way.
* **SUB-QUESTION CLOSED (measured, same session):** buffering is *not* the cost.
  `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER` 50 vs 2500 is neutral
  (15.592/15.596 and 15.624/15.673 tok/s, interleaved, 256 tokens) ⇒ commit
  boundaries cost nothing and the ~7 ms of unaccounted step time is
  **per-dispatch front-end cost** (~14.5 µs × 481 = 7 ms). Only *fewer dispatches*
  help; no env knob fixes this.
* **Pointers:** the two ops are `crates/kernels/src/linear.metal:843`
  (`post_attn_pre_ffn_dual_transform`) and the `post_ffn_out` encodes at
  `crates/engine/src/model.rs:2963`/`:3046`; the dual transform is encoded at
  `model.rs:2525` (`encode_post_attn_pre_ffn_dual_transform`, stamps at
  `:2483`/`:2541`). Read `model.rs:2440-2560` and `:2930-3060` for each input's
  *producer* dispatch, then fold the elementwise op into that kernel's epilogue
  (same order, same rounding). 120 of 481 dispatches (25 %) disappear if both fold
  cleanly: estimated 3.0-3.7 ms of the step ⇒ **16.4-16.8 tok/s**, exactly the
  16.5 target.
* **On 17.5:** unreachable on this axis — it needs the entire ALU cost to vanish
  (zero-ALU bound 17.4-17.7, measured 230.8 GB/s at the production shape), and the
  decode is mandatory. 16.4-16.8 is the honest top of T14 + T6-A.

**SUPERSEDED — every estimate in the "Ceiling", "SUB-QUESTION CLOSED" and
"Pointers" paragraphs above is refuted by the measured result at the top of this
task** (3.0-3.7 ms → 0.95 ms; 481 dispatches → 707; "34 µs per dispatch is launch
cost" → 0.7 µs/dispatch measured by ablation in `spec/decode-25tok-peak-bandwidth`
T5.10/T5.12 and re-measured here; "the ~7 ms is per-dispatch front-end cost" →
`spec/decode-25tok-peak-bandwidth` T5.12 measured **7.32 ms/step with every kernel
ablated**, i.e. with *zero* dispatches, so that 7 ms is not dispatch-attributable).
Do not re-open the launch axis without a new mechanism, not a new count.

---

## T15 — [x] Can any byte-level rearrangement of the packed weights lift the read rate? **NO** (commit `279b7743`)

*User question (2026-10-18), answered with measurements: today's matvec reads
199.7-205 GB/s at the production shape; the clean-coalesced reference in this
probe is 211-214 GB/s. Can a `packed[]` layout change close that gap without
touching decoded values, the lane→code map, or the f32 accumulation order?*

* **Files:** `crates/engine/examples/alu_boost.rs` (24 arms; identity-checked
  lane maps; CPU derivation of the shipping map guarded by `include_str!` against
  `linear_repacked.metal:4145-4176`), `evidence/t15-medians.txt` (record),
  `evidence/t15-run{1..5}.txt` (raw), `evidence/t15-sabotage-{a,b,c}-*.txt`.
  No product file changed ⇒ no oracle movement to prove, nothing ported.
* **In scope:** only *which bytes each lane asks for* — repacks, request maps,
  lane→word assignments. Prefetch/software-pipelining of loads is T10
  (rejected by the user) and is measured here only as a bound.
* **Protocol:** 5 runs, arms interleaved *within* a run, medians of 7 rounds each;
  same-run ratios only (box: 1.4-1.5 GiB top-unused, 1910 MiB swap throughout;
  the per-run `arm_seq` control drifted 6.0-107.4% *inside* single runs).
* **Identity gates:** 12 arm pairs, 81 920 lane-words each, **0 differ in every
  run** — the shipping map (`arm_q32_*`) reproduces the two-direct-load window
  (`arm_x32_*`) exactly, as do the rotated copy and the 24-request floor. Three
  sabotage probes each **seen to fail** before being reverted: neighbour-lane
  index `q+1→1` ⇒ 20 480 differ (exactly the ¼ `q==3` lanes), rotation
  `18→6` ⇒ 81 920 differ, shuffle source `j1→j0` ⇒ 81 847 differ. A timing
  sanity assert (`gb/s < 256`) guards T3's optimised-away-loop artifact, and the
  per-lane stores were fixed from a 2 560-word race to 81 920 real lane-words —
  the inherited instrument could not have detected any of these.
* **RESULT (medians of 5 runs, GB/s):** coalesced ceiling `arm_seq` **211.1**;
  shipping map at 1 load in flight `arm_q32_1x` **188.9**, at 8 in flight
  `arm_q32_8x` **204.5**; two-direct-load window `arm_x32_shift` **191.1** /
  `arm_x32_8x` **207.5**; rotated-tile copy `arm_qrot_1x` **187.7** /
  `arm_qrot_8x` **206.0**; request floor `arm_q24_1x` **152.7** /
  `arm_q24_8x` **123.0**; one extra shuffle `arm_q32_s2` **160.5**.
  Same-map ILP 8 vs 1: q32 **+8.4%**, x32 **+8.6%**, ring1 **+6.7%** — positive
  in **all five runs** (min +7.0%, +3.7%, +5.5%).
  Value-preserving map changes at matched ILP: x32_shift 101.5% (96.5-104.1),
  qrot_1x 99.4% (98.4-102.5), x32_8x 100.1% (99.1-103.5), qrot_8x 101.1%
  (98.4-103.1) — **every one crosses 1.0 across the 5 runs**; the request-count
  reductions are negative in **every** run (q24_1x −18.1%, q24_8x −40.1%,
  q32_s2 −15.5%).
* **VERDICT — NO.** The repack tried end-to-end (6-word rotation of every 96 B
  tile, moving the ring's wrap) is 99.4%/101.1% of the unmodified fetch, i.e.
  noise; removing requests makes it strictly worse (a warp shuffle costs more
  than the duplicate request it removes — and the duplicate is free, the
  coalescer serves 32 requests over 24 unique words in ~1 transaction, DRAM
  amplification 1.000× per `probe_vecld_window_widening.rs`). The 204.5-208.1
  band the ILP-8 arms reach is 96.9-98.6% of the coalesced ceiling and production
  already measures **199.7-205 GB/s** — inside it. **The gap to the coalesced
  reference is loads-in-flight, not the word map**, which is T10's rejected axis.
  The two diagnostics that would clear a 5% gate (`arm_seq96_1x` +5.1%,
  `arm_ring1` +2.6%) do not decode and do not deliver the second word; their
  realizable counterparts are −18%/−40% and 0%.
* **Not spent (would have been required):** packer reorder in
  `crates/engine/src/exl3.rs` + index arithmetic in `linear_repacked.metal`, a
  full 411-tensor repack, fresh digests, production-shape A/B, 256-token chat
  A/B. No candidate passed the gate at matched ILP, so none was ported.
* **Instrument warning (recorded because it nearly shipped a false claim):** the
  first build printed `VERDICT: a T15 arm clears the 5% gate -- port it` by
  scoring a candidate against the **1-deep** reference while the candidate ran
  8-deep — i.e. it priced the loop shape and awarded the win to
  `arm_q32_8x`/`arm_qrot_8x`, one of which *is the unchanged shipping map*. The
  gate is now evaluated only at matched ILP and only over arms that produce the
  shipping values; `run5` carries the corrected print, `run1-4` keep the raw
  numbers with that one line superseded by `t15-medians.txt`. Reproduce:
  ```sh
  CARGO_TARGET_DIR=target cargo build --release -p kaplumba-engine --example alu_boost
  scripts/gpuq try -- ./target/release/examples/alu_boost
  ```
