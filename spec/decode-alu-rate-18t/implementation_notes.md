# Implementation notes — decode-rate (ALU) closure

Dense, factual, append-only. Written so a fresh session can reproduce every
number from the notes plus the committed evidence files.

## 0. Environment and exact commands

* Box: M4 Pro, 20 GPU cores, 24 GiB unified, **273 GB/s spec bandwidth**.
  Measured streaming ceilings on this box state: 216.7 GB/s in the probe's own
  256 MiB footprint, 245-253 GB/s synthetic (older record), 253.7 GB/s for the
  lm_head shape (6 bpw, row-major) measured 2026-10-18.
* Model: `~/.kaplumba/models/Gxma-repacked` (`bits 3.0`, `head_bits 6`).
* Weights per token, from `quantization_config.json` `stored_tensors[*].n_bytes`:
  **12.0552 GB** — gate 2604.3 + up 2604.3 + down 2604.3, q/k/v sliding 1754.0,
  q/k full 273.0, o_proj 1157.8, lm_head 1057.5. (50 sliding + 10 full layers:
  `qkv_proj` 50/step, `qk_proj` 10/step.)

```sh
cargo build --release -p kaplumba-engine --example alu_boost
scripts/gpuq try -- ./target/release/examples/alu_boost          # model-free
cargo test --release -p kaplumba-engine --test live_kernel_bit_exact
cargo test --release -p kaplumba-engine --test perf_probe_head_vs_layers
```

`KAPLUMBA_DECODE_PROFILE=step|kernel` is the honest decode instrument;
`KAPLUMBA_GPU_PROFILE=1` alone does **not** profile decode. Kernel mode distorts
(span 72.5 ms vs step 63.1 ms), so only ratios are valid there.

## 1. T1 — the ALU instrument reproduces (2026-10-18)

`evidence/alu_boost-t1.txt`. Gates passed: decode transcription verified against
an independent Rust reference; `arm_decode` vs `arm_decode_u4` **0 differ over
2560 words** (the 4-deep unroll is bit-exact).

* int pipe **91 G warp-instr/s**, fp pipe **116.9-118.7 G**, both linear in chain
  count — genuine issue ceilings.
* The `p2_mix` arm reports **14.3 G** (0.12x), i.e. a 32-live-register spill
  artifact, not a port-conflict measurement. **Do not quote it as a ceiling.**
* 256 MiB ring footprint: `seq` 216.1, `ring1` 193.6, `ring3` 179.6,
  `extract` 161.0, `decode` 155.7 GB/s → pattern −17 %, extraction −10 %,
  decode −3 %. **These three ratios are NOT production's**: the extract/decode
  arms build a **64-bit `ulong` window**, which the shipping kernel does not.

## 2. T3 — the decisive measurement: extraction is free, decode is the ALU

`evidence/alu_boost-t3b-run{1,2,3}.txt`, `alu_boost-t3c-run{1,2,3}.txt`. Added
three arms mirroring the **shipping** window form (`A_hi = (w0<<sh)|(w1>>(32-sh))`,
`A_lo = w1<<sh`, two words) so production's op mix is actually measured:

| arm | run1 | run2 | run3 | median GB/s |
|---|---:|---:|---:|---:|
| `arm_seq` coalesced ceiling | 208.1 | 214.1 | 217.7 | **214.1** |
| `arm_ring1` 1 load/lane/tile | 192.4 | 194.5 | 195.8 | **194.5** |
| `arm_x32_shift` shipping window + 8 extracts | 188.0 | 190.9 | 193.5 | **190.9** |
| `arm_x32_bfe` same values, `extract_bits()` | 189.9 | 192.6 | 190.8 | **190.8** |
| `arm_x32_decode` + real `decode_state_mcg` | 167.0 | 171.6 | 170.2 | **170.2** |

Consequences, all measured:

1. **The 8 field extractions cost 1.9 %** off a load-only arm (190.9 vs 194.5).
   There is nothing to win in `>> k & 0xffff`; the spec's R3-ii/R3-iii candidates
   were aimed at the wrong instructions.
2. **`extract_bits()` is neutral** (190.8 vs 190.9, inside a 6.5-29.2 % cross-round
   drift). The compiler is already folding shift+and. R3-v is closed.
3. **The decode step is 10.8-12.5 %** (`x32_decode` vs `x32_shift`). This is the
   whole ALU cost, and its op sequence — `v*M`, `0x3b603b60 ^ (v & 0x8fff8fff)`,
   `as_type<half2>`, `h.x + h.y`, `float(...)`, `acc +=` — is the EXL3 format
   definition. Bit-exactness forbids restructuring the half-precision add and the
   f32 accumulate order, so the available reduction is ~1 of ~6 ops per field.
4. **2 loads is already as good as 1** (190.9 vs 194.5 with the shipping form's
   extra ALU included), so the load-count axis is spent: the shipping kernel is
   not paying for its second word.

### 2.1 The false claim this nearly produced

The first version of `arm_x32_shift`/`arm_x32_bfe` accumulated a local `codes`
and never read it: the compiler deleted the whole loop. Both arms reported
**1624 GB/s** (7.5x DRAM) and their mutual identity check passed **trivially, on
two identical constants**. It was caught by arithmetic, not by the check:
16.9 G tiles/s x ~40 ops/tile = 710 G warp-instr/s against a 91 G ceiling.
Fix: every probe body must end by writing the accumulator (`acc += float(codes);`).
This is the third false-coverage incident in this repo; the check that "passes"
must be shown to be able to fail.

## 3. What the above does to the spec's arithmetic

* Production measured today: **205 GB/s** aggregate (12.0552 GB / 58.73 ms),
  `down @3bpw` 199.7 GB/s at the real layer shape, 63.08 ms/step, 15.67 tok/s.
* The entire dequant-ALU axis is worth **~11-12 %** at the production shape
  (prior record's ALU-free ablation bound 230.8 GB/s agrees: 230.8/205 = +12.6 %).
* Therefore **the ceiling of any bit-exact op-reduction work is ~17.4-17.7 tok/s
  at short context**, and 18.0 is unreachable on this axis. Not a prediction:
  12.0552 GB / 230.8 GB/s = 52.2 ms + 4.4 ms of non-matvec work = 56.6 ms.
* The remaining ~10 % gap to the coalesced ceiling is the ring load pattern
  (194.5 vs 214.1 in the probe's own footprint), whose one bit-exact cheap route
  (`simd_shuffle` cooperative load) is already a recorded negative, 180.5 → 146.5.
* Bytes, not ops, are the only axis with real headroom: at 2.75 bpw the same
  kernel and byte rate give 17.2 tok/s, at 2.5 bpw 18.7 — both are quality-gated
  and therefore outside this spec's constraints (no quality loss, 3.0 bpw).

## 4. Dead ends (do not re-try, with numbers)

| lever | result |
|---|---|
| `simd_shuffle` cooperative load | 180.5 → 146.5 GB/s |
| threadgroup-staged `uint4` `_u4` | 180.5 → 173.7 GB/s |
| remove-dequant `_nod` | −26.7 % (confounded) |
| half2 accumulation (`arm_decode_h2`) | 0.890x (slower; changes rounding) |
| tile repartitioning (`tpi` 2/4/8) | reassociates; not shippable |
| 4-deep strided unroll beyond production's shape | `arm_decode4` 163.3 → `arm_decode8` 164.5 = **+0.7 %**, below any usable port gate |
| `extract_bits()` for the 8 fields | neutral (190.8 vs 190.9) |
| T14k/T14l port into the shipping kernels | chat A/B neutral (15.29/15.30/15.29 medians) |

Production already processes **4 tiles/lane/iteration** (two trips of two tiles,
`_a`/`_b` accumulator sets), i.e. it is at the probe's `arm_decode4` shape. Any
"unroll it again" task starts from `arm_decode8`'s +0.7 %, not from
`arm_decode`→`arm_decode_u4`'s +4.4 %.

---

## Session block 2 (2026-10-18, evening): multiplier priced, extract_bits landed

### The integer multiplier is 1/3 rate — every earlier int-op count was mis-priced

`examples/alu_boost.rs`: `p2_kind` took a `mode` (0 = shipped 3-op chain,
1 = multiply only, 2 = int add only, 3 = mask+xor only); new arms `p2_mul16`,
`p2_mul32`, `p2_add16`, `p2_ax16`. `p2_ax16` is counted as 2 ops/chain: if the
compiler fused and+xor into one `lop3` the reported rate would halve, and it does
not (108-110 G is not 54 G).

Medians of 2 interleaved runs, G warp-instructions/s at 32 lanes
(`evidence/alu_boost-t4-mul-run{1,2}.txt`):

| arm | what it issues | G warp-instr/s | lane-ops/s |
|---|---|---:|---:|
| `p2_add16` | int add, 1/chain | 102.4-102.8 | 3.28-3.29 T |
| `p2_ax16` | and, xor, 2/chain | 108.5-110.1 | 3.47-3.52 T |
| `p2_mul16` | multiply, 1/chain | **29.8-30.7** | **0.95-0.98 T** |
| `p2_mul32` | multiply, 32 chains | 30.5-30.6 | flat |
| `p2_int16` | mul+and+xor, 3/chain | 90.8-91.4 | mul-limited |

`p2_int16`'s 91 G is *explained* by this: 16 muls/iteration cost the same pipe
time as its 32 bitwise ops (16/30 ≈ 32/105). The earlier reading of 91 G as "the
int ceiling" was really the multiply's ceiling.

Per 8-code call the decode is ≈ 8 muls (≈ 27 int-op equivalents) + 16 mask/xor +
6-12 extraction + 4 window build ⇒ the multiply is ~45 % of the decode's pipe
time, the decode is ~11 % of the step ⇒ **a value-identical multiply-free decode
is worth ~5 % (15.67 → ~16.5 tok/s)**. This is the number that closes copilot
round 1's rank-1 (rolling product): it swaps one 1/3-rate multiply for a 64-bit
subtract/shift/add plus two `C*r` terms.

### T6-A: `extract_bits` spelling in the three fast-path helpers

`crates/kernels/src/linear_repacked.metal` — the six in-`A_hi` fields of
`extract_v_mcg_32` (both overloads) and `accumulate_mcg_32` are now
`extract_bits(A_hi, k, 16u)`; the two cross-boundary fields keep
`((A_hi << s) | (A_lo >> t)) & 0xffff`; the per-field scalar reference at `:178`
(`decode_state_mcg((A_hi >> 16) & 0xffffu)`) is deliberately untouched.

Evidence, all committed:
* `evidence/extract-bits-oracle.txt` — `live_kernel_bit_exact`: 0/5376 diff on all
  six `down_proj` dispatch shapes, plus `gate_proj`/`o_proj` lines at 0 diff.
* `evidence/extract-bits-oracle-fused.txt` — `fused_bit_exact`: 13 passed.
* `evidence/extract-bits-sabotage-live.txt` / `-fused.txt` — the same two tests
  with a single offset changed (`16u → 18u`) in `accumulate_mcg_32` and in the
  `v[8]` overload: `live_kernel_contiguous4_is_bit_exact_against_colmajor` panics
  at `live_kernel_bit_exact.rs:190`, and `fused2_*`/`fused3_*` FAIL at
  `fused_bit_exact.rs:213/306`. The pass is therefore not vacuous.
* Tooling trap, recorded because it produced a **vacuous sabotage**: `sed -i ''
  '0,/re/s//x/'` is a GNU address form that **BSD `sed` accepts and ignores** —
  exit 0, no change, test passes, and a "sabotage verified" claim would be false.
  Use line addressing (`99s/a/b/`) or perl `-0pi -e` without `/g`.

### The perf A/B is VOID — box state, not a neutral result

Instrument: `crates/engine/tests/perf_probe_head_vs_layers.rs`, arm of record
`ctl:down shape @3bpw` (production entry point, real layer weights, 21504×5376).

```sh
cargo test --release -p kaplumba-engine --test perf_probe_head_vs_layers --no-run
B=$(ls -t target/release/deps/perf_probe_head_vs_layers-* | grep -v '\.d$' | head -1)
cp "$B" /var/folders/tp/wz3877_s1z756p1kcsz3_d4h0000gn/T/opencode/t14k-ab/kaplumba-tight-baseline
KAPLUMBA_TEST_MODEL=$HOME/.kaplumba/models/Gxma-repacked \
  scripts/gpuq try -- "$B" --ignored --nocapture | grep 'ctl:down shape @3bpw'
```

The `.metal` is embedded in the test binary, and the binary **filename does not
change** when the kernels change — copy the "before" binary aside *before* editing
the kernel, or the baseline is overwritten in place.

| measurement window | binary | ms/call | GB/s |
|---|---|---:|---:|
| baseline (first) | pre-change | 0.2158 / 0.2169 | 199.8 |
| +20 min, 6 interleaved runs | pre **and** post | 0.447-0.477 | 93.7-96.9 |
| same window, control arm | `ctl:down shape @6bpw` | 0.599-0.609 | 100.8 → 71.1 |

Both binaries degrade together and the 6 bpw control degrades in proportion ⇒ the
box, not the change. No stray process (`pgrep -fl 'target/|kaplumba|perf_probe|
alu_boost|gemv_shape|live_kernel|fused_bit|gpuq'` clean), no thermal record
(`pmset -g therm`: "No thermal warning level"), 6.4 GiB top-unused, 1.99 GiB swap.
This is the box's documented multi-x swing (`spec/decode-18tps-sustained`); the
change is **unmeasured for speed** and must be A/B'd interleaved in a healthy
window before R6's ≥ 2 % gate can be called.

### Copilot consultation (user directive: iterate until something appears)

`copilot -p "$(cat spec/decode-alu-rate-18t/copilot-roundN.md)"`; briefs and raw
answers are committed. Round 1 ranked: rolling product → constant-multiply
strength reduction → lane-class specialisation → scheduling/registers. Round 2
estimated the instruction floor at ~57 vs the shipped ~64 per 8-code call and
pinned the removable budget on the extraction. Constraint discovered while
applying it: the cross-boundary fields can only be cheapened if the lane's `sh0`
is compile-time constant, but `sh0 = (24·lane + 755) mod 32` hits all four values
{19, 11, 3, 27} inside every warp, and each lane's tiles are pinned by the
bit-exact reduction order ⇒ no bit-exact branchless form beats the funnel spelling.

### Dispatch census (T14 lead): 481 dispatches per decode step

`KAPLUMBA_DECODE_PROFILE=kernel` needs **> 8 generated tokens** before it records
anything: with `--max-new-tokens 6` it printed `dp_warmup_skipped=6
dp_steps_recorded=0` and an empty table, which looks exactly like a broken
instrument. With 40 tokens: `dp_warmup_skipped=8 dp_steps_recorded=32`, span
71.087 ms/step median (profile distortion vs the 63.08 ms step-mode span), and
**counts that are totals over those 32 steps** (1920 = 60 layers × 32).

Per decode step: gate_up_gelu 60, down_proj 60, qkv_proj 50, o_proj 60,
attention 60, qk_proj 10, kv_norm_rope_cache 60, post_ffn_out 60,
post_attn_pre_ffn_dual_transform 60, head/gemv 1 = **481 dispatches, 8.0/layer**
(`evidence/dp-kernel-dispatch-count.txt`). own_ms/step as reported: gate_up 25.254,
down 12.831, qkv 8.516, o_proj 6.180, head 4.169, attention 1.964, qk_proj 1.909,
post_ffn_out 1.024, post_attn_pre_ffn_dual 1.021, kv_norm_rope_cache 0.314.

The two `post_*` elementwise kernels are 1.02 ms/step each — 34 µs per layer for a
handful of [1×5376] vectors (≤ 0.1 µs of traffic): **850x their bandwidth bound**,
i.e. launch/drain overhead, not work. `KAPLUMBA_TRACE_GEMV=1` prints only one line
per *distinct* kernel (4 lines for a whole run), so it cannot be used to count
dispatches.

Same session, box state: `decode_tok_s` **13.475** (baseline 15.674), span 71.09
vs 63.08 ms/step, down-arms 0.447-0.477 vs 0.216 ms — roughly **1.5-2x slow**,
which is why T6-A's A/B is void and T14's must be interleaved.

### Dispatching: the buffer knob is neutral; the cost is per dispatch (box recovered)

`KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER` exists (`crates/kernels/src/encoder.rs:280`,
default `MAX_DISPATCHES_PER_BUFFER = 50` at `:223`) with a doc comment that explains why
50 was chosen (host encode ~5 ms/step overlaps the ~63 ms GPU run). Interleaved,
256 tokens, temp 0, same binary:

| pair | 50 dispatches/buffer | 2500 |
|---|---:|---:|
| 1 | 15.592 tok/s | 15.596 |
| 2 | 15.624 | 15.673 |

Neutral ⇒ **commit boundaries cost nothing** (the host stays ahead), so the ~7 ms of
the 63.079 ms step that is *not* kernel own-time is **per-dispatch front-end cost**:
7 ms / 481 dispatches ≈ 14.5 µs each. The only lever on this axis is *fewer
dispatches* (T14), not bigger buffers.

Box state in the same window: `decode_tok_s` **15.59-15.67** vs 13.475 under memory
pressure (0.8-1.1 GiB top-unused, 1982 MiB swap) — i.e. the 1.5-2x loss is
recoverable and tracks free memory, not a permanent condition. Consequence: T6-A's
A/B must be run in a window where `gpuq status` shows ≥ 6 GiB unused, interleaved.

T6-A reading in this window: the rebuilt binary (with `extract_bits`) measures
15.592-15.673 against the pre-change baseline 15.674 ⇒ **neutral within noise**,
consistent with the probe's `x32_shift` 190.9 vs `x32_bfe` 190.8. The spelling is
kept (it is bit-exact and gives the compiler the option), but it must not be
reported as a win.

### T14: the launch axis is closed — 707 dispatches, 0.95 ms of ceiling, no bit-exact fold

Subagent session, 2026-10-18 18:4x-19:0x. Branch `stepwise-clean-3724c01` (HEAD
`677403ba`), binary `target/release/kaplumba` sha256
`c8ca1b7f1dcf1090a556ee3f74fc1e1ef986e91f` (**no product change was made**; this
entry is measurement + records only). Full argument and raw numbers:
`evidence/t14-ablation-ceiling.txt`; raw logs `evidence/t14-*.txt`.

**1. The 481 is a stamp count; the real dispatch count is 707/step.**
`KAPLUMBA_COUNT_BUFFERS=1` (the counter at `crates/engine/src/model.rs:243`,
fed by `MetalEncoder::dispatches_encoded()`) on an unprofiled 64-token run:
`BUFFERS per_step=2.52 | DISPATCHES per_step=706.9`, `decode_tok_s=15.759`. The
*same binary* under `KAPLUMBA_DECODE_PROFILE=kernel`: `DISPATCHES per_step=722.0`,
step span 71.8 ms, `decode_tok_s=13.562`. The profiler's table `count` is
per-**stamp** (`GpuProfile::stamp` → `commit_stamped`, `model.rs:893`), sums to
**546**/step (not 481 — 481 is that sum missing the `norm_transform` row and the
five head/chunk rows), and `crates/engine/tests/perf_probe_fusion_census.rs:12`
already said so in its header. The `own_ms` column is a command-buffer span, not
removable wall-clock cost, and in the profiled run it is measured under a loop
that is 2.2 tok/s slower than shipping.

**2. Ceiling of the axis: +0.235 tok/s (0.95 ms/step), measured by ablation.**
`KAPLUMBA_ABLATE=finalize_o_proj,finalize_post_ffn` removes both 1-TG finalizes
entirely — kernel *and* dispatch, i.e. their work too, so it is a strict upper
bound on any fold. Interleaved A B A B A B, 256 tokens, same window: baseline
median **15.602** (15.594/15.602/15.623) vs ablated median **15.837**
(15.831/15.837/15.847) ⇒ **+0.235 tok/s**; a second window of 3 more pairs gave
+0.243, so **6 pairs total: 15.592 → 15.829, +0.238 tok/s, 0.98 ms/step, win in
every pair**. A perfect fold therefore tops out at
~15.84 against a ≥ 16.0 gate. T14's 3.0-3.7 ms was 3.2-3.9x optimistic. The
ablated arm's dispatch count is 645.9/step (-61: the 120 removed minus ~59
next-layer norm dispatches that come back because
`cross_layer_fusion_applies` (`model.rs:1388-1400`) also switches off when
`finalize_post_ffn` is ablated); `finalize_o_proj` alone is 646.9 (-60, one per
layer, text visibly corrupted).

**3. Controls (same window, same protocol):** `ABLATE=o_proj_gemv` **+1.839**
(15.595 → 17.434; T5.12's number was +1.85) and `ABLATE=input_transform`
**+0.035** (15.591 → 15.626; T5.10's was +0.031, 0.12 ms) — the instrument is
live and resolves a 0.14 ms effect. `ABLATE=post_attn_pre_ffn` moves the dispatch
count by **0** (706.9 → 706.9): the standalone `post_attn_pre_ffn_dual_transform`
(`model.rs:2525`, `linear.metal:843`) is **not in the shipping path** for this
checkpoint — `gate_up_share_input_signs` is true, so `model.rs:2545` is taken and
`linear_finalize_o_proj_and_pre_ffn_transform_sk2` (`model.rs:2258`,
`linear.metal:992`) runs under the `post_attn_pre_ffn_dual_transform` *label*.
Baseline across 9 A-runs: 15.538-15.644.

**4. Why there is no bit-exact fold (this is the part that closes the task).**
Producer of `raw` for both ops is `encode_gemv_raw_sk2` (`linear.rs:2582`) →
`linear_gemv_ishizuki_k3_colmajor_2col_sk2` (`linear_repacked.metal:4145`),
336 threadgroups × 256 threads (`linear.rs:2607-2627`):
* the grid does **not** cover the output once — it writes
  `y[sk * N + tn * 16u + lid]` with `sk = tg % 2`
  (`linear_repacked.metal:4137`), so `raw[i]` and `raw[N+i]` are produced by two
  *different* threadgroups, and both finalizes open with that cross-TG add
  (`linear.metal:1278-1281`, `1516-1519`);
* the op is **not elementwise** — each carries a global RMS reduction over all
  5376 elements with a frozen order (256-way accumulation, 21 steps, then a
  9-level tree: `linear.metal:1291-1304`, `1307-1323`, `1530-1545`, `1563-1578`)
  whose scalar scales every output.
A one-dispatch fold needs a grid barrier twice (join the split-K halves; publish
`inv` before the apply loop). Metal has none; a spin barrier over 336
threadgroups (only a subset resident) can deadlock and has nondeterministic
arrival order; making the sum grid-independent means reassociating it, which
moves the digest — rejected by the task's hard rule. Dropping split-K removes the
first dependency but not the second, and `KAPLUMBA_O_NOSK` measured -0.25 tok/s
(T5.11). **Both folds are skipped, not approximated** (task rule 3), so there is
no code change and no oracle to move.

**5. For whoever reads this next.** The two `post_*` rows are the *most fused*
code in the step, not unfused leftovers: `linear_finalize_o_proj_and_pre_ffn_transform_sk2`
does split-K reduce + o_proj signs + post-attention RMSNorm + residual + pre-FFN
RMSNorm + gate input transform in one dispatch, and
`finalize_post_ffn_and_next_input_norm_transform` does the same for the FFN plus
**layer L+1's** input RMSNorm and q transform (cross-layer, T3 fusion). The
remaining levers on this step are not dispatch count: (i) GEMV bandwidth
(12.039 GB/token at 203 GB/s = 59.3 ms — `perf_probe_fusion_census.rs`), (ii) the
element layer's 1.52 ms total (T5.12), (iii) the **7.32 ms/step that remains with
*every* kernel ablated** (T5.12), which is host/loop/sync overhead and is *not*
dispatch-attributable — the "~7 ms = 14.5 µs × dispatches" inference in this file
above is wrong for exactly that reason. The launch axis has no ≥ 3 ms in it.

---

## Session block 3 (2026-10-18, late): T15 — the word map is not the lever (answered NO)

**The question, verbatim from the user:** the production matvec reads 199.7-205
GB/s (`perf_probe_head_vs_layers.rs`, `ctl:down shape @3bpw`); the probe's clean
coalesced reference reads 211-214 GB/s. Can any *byte-level rearrangement of the
packed weights* close that gap — same values, same lane→code map, same f32
accumulation order, same 96 B tile, same 3.0 bpw? A "no" with numbers was an
acceptable answer, and is the answer.

**Scope rule that decided the design.** The user rejected the load-timing axis
(T10: "NO NO NO NO NO PATTERN THING", no prefetch, no pattern restructuring).
What remained in scope was exactly *which bytes each lane asks for* — repacks,
request maps, lane→word assignments. Every arm below therefore differs from the
shipping fetch **only** in that respect; the ILP arms exist as a *bound*, not as
a candidate.

### 3.1 What the instrument does now (and two defects it had)

`crates/engine/examples/alu_boost.rs`, part 1, 24 arms, 256.0 MiB footprint,
2 796 202 tiles × 96 B, all arms interleaved within one run and medians taken
over 7 rounds per run.

* **The map was ground-truth verified, not assumed.** The kernel's own lines
  (`linear_repacked.metal:4145-4176` load map, `:4258` window) are pulled in with
  `include_str!` and asserted, so a kernel edit that moves the map breaks the
  example instead of silently invalidating the arms. Per lane `l`, quad
  `g = l>>2`, `q = l&3`: `sh = (24l+755)%32 = {19,11,3,27}[q]`; the window needs
  `j0 = ((24l+755)/32)%24` and `j0+1`; the kernel loads ONE word `own =
  (3g+q+23)%24` (= `j0` for `q<3`, = `j1` for `q==3`) and gets the other from lane
  `q+1` by one quad shuffle (`q==3` reads lane 2). The warp's 32 requests cover
  the tile's 24 unique words with exactly 8 duplicates
  (`{2,5,8,11,14,17,20,23}`), amplification 1.333.
* **Defect 1 (inherited, fixed): the output store was a race and the comparison
  was over 2 560 words.** The WIP arms ended in
  `out[tgid * 8u + sg] = acc + float(lane);` — one address written by all 32
  lanes, so per-lane differences could not be observed even in principle, and the
  buffer compared was `2560 * 4` bytes. Stores are now per lane
  (`out[(tgid*8u+sg)*32u+lane]`, `OUT_WORDS = GROUPS*TPT = 81 920`) and all
  81 920 lane-words are compared.
* **Defect 2 (inherited, fixed): no timing sanity check.** T3 shipped a 1 624 GB/s
  artefact when a loop was optimised away. There is now a hard assert
  (`gb/s < 256.0`) plus a read-after-store of the accumulator in every arm.
* **The loop shape was rebuilt as `tile_loop(ilp, body)` — a "chase"** that
  iterates `t, t+S, t+2S, …` for `S = GROUPS*8` tiles. Consequence: every `_8x`
  arm visits its tiles in the *same order* as its `_1` twin, so all eight
  identities below hold exactly, and the ILP comparison is not confounded by a
  different tile order (the inherited `tpi`-style arms did reorder — that alone
  would have made the ILP claim unprovable).
* **What the identity check does and does not prove.** The compared number is
  `acc`, the sum of the **raw 16-bit fields** (`codes += int(c0.x + …)`) over the
  thread's 34 tiles (2 796 202 tiles / 81 920 threads) — not the decoded values:
  all T15 fetch arms share `QUAD_BODY`, which is the kernel's *window* only
  (`A_hi = (wa<<sh)|(wb>>rsh)` and the eight shift/mask fields). The shipping
  decode (`0x3b603b60 ^ ((c*0xCBAC1FED) & 0x8fff8fff)` → `half2` → `dot`) is a
  pure function of those fields and is applied **identically in every arm**, so
  equal fields ⇒ equal decoded output; the decode-bearing arms stay T3's
  `arm_x32_decode`/`arm_decode`. The *constructive* half of the proof is the
  per-lane `assert_eq!((wa, wb), (j0, j1))` over all 32 lanes plus the shared
  window expression (the kernel's own lines, `include_str!`-guarded); the
  accumulator comparison is the empirical backstop. Residual weakness, stated
  because it is real: a per-tile field-set difference that cancels in all 81 920
  sums is not excluded by it — the three sabotages below are what show the check
  has teeth in practice.

### 3.2 The arms and what each one isolates

| arm | fetch | second word | decode | isolates |
|---|---|---|---|---|
| `arm_seq` | coalesced 1 word/lane, 128 B rows | — | — | the DRAM ceiling |
| `arm_ring1` | ring map, 1 load/lane/tile | no (window only) | no | the ring *pattern* |
| `arm_seq96_1x/8x` | 96 B tile, 24 words in lane order | no | no | the 96 B tile itself |
| `arm_x32_shift/bfe/decode` | 2 direct loads/lane | yes | no/yes | the ALU, at the shipping window |
| `arm_q32_1x/8x` | **SHIPPING**: 1 load + 1 quad shuffle | yes | yes | the production fetch |
| `arm_q32_s2` | shipping map, 2 warp shuffles | yes | yes | the price of the shuffle |
| `arm_q24_1x/8x` | 24 loads (lanes 24-31 idle) + 2 warp shuffles | yes | yes | the request-count floor |
| `arm_qrot_1x/8x` | shipping map on a **6-word rotated tile copy** | yes | yes | a real repack (moves the wrap) |

The `arm_decode*` / `arm_extract` arms are T1/T3's, unchanged, and reproduce
their old numbers (here → recorded earlier): `arm_decode` **153.4** median
(148.5-157.0) → 155.7 (T1); `arm_x32_shift` **191.1** → 190.9 (T3);
`arm_x32_decode` **171.9** → 170.2 (T3); `p2_int32` **90.8 G** warp-instr/s →
90.6-91.0 (T12); `p2_mul32` **30.4** → 30.5-30.6; `p2_add16` **102.3** → 102.4-102.8;
`p2_ax16` **110.4** → 108.5-110.1. The instrument is still calibrated.

### 3.3 Numbers (medians of 5 interleaved runs; full table + per-run ratios in `evidence/t15-medians.txt`)

* Ceiling: `arm_seq` **211.1** GB/s. Shipping map `arm_q32_1x` **188.9** →
  `arm_q32_8x` **204.5**. Two-direct-load window `arm_x32_shift` **191.1** →
  `arm_x32_8x` **207.5**. Rotated copy `arm_qrot_1x` **187.7** →
  `arm_qrot_8x` **206.0**. Request floor `arm_q24_1x` **152.7** →
  `arm_q24_8x` **123.0**. One extra shuffle `arm_q32_s2` **160.5**.
* **Same map, ILP 8 vs ILP 1 (`arm_q32_8x/arm_q32_1x`): +8.4% median, positive in
  all 5 runs (min +7.0%).** x32: +8.6% (min +3.7%); ring1: +6.7% (min +5.5%).
* **Matched-ILP, value-preserving candidates vs the shipping fetch:** x32_shift
  101.5% (96.5-104.1), qrot_1x **99.4%** (98.4-102.5), x32_8x 100.1%
  (99.1-103.5), qrot_8x **101.1%** (98.4-103.1). Every one crosses 1.0 across
  runs: none is a win, all are noise.
* **Request-count reductions lose in every run:** q24_1x −18.1%, q24_8x −40.1%,
  q32_s2 −15.5%.
* At 8 loads in flight every map lands in **204.5-208.1 GB/s = 96.9-98.6% of the
  coalesced ceiling**, and production already measures 199.7-205 — inside that
  band. That is the whole answer: **the gap is loads-in-flight, not bytes-asked-for.**

### 3.4 The two diagnostics that *would* clear a 5% gate, and why they are not candidates

`arm_seq96_1x` (lane-order 96 B tile, +5.1% vs `arm_q32_1x` at the median) and
`arm_ring1` (+2.6%) do not deliver the second window word and do not decode, so
they never pay the redistribution cost. Their realizable counterparts are exactly
the arms that do pay it: `arm_q24_*` (−18%/−40%, 24 loads + 2 warp shuffles) and
`arm_q32_*` (0%). The mechanism is simple: a duplicate request is **free** (the
coalescer serves the warp's 32 requests over 24 unique words in ~1 transaction;
`probe_vecld_window_widening.rs` recorded DRAM amplification **1.000×**), while a
warp shuffle is not (−15.5% for one, at a fixed request stream).

### 3.5 Sabotage evidence (AGENTS.md §3.4) — three probes, all seen to fail

| sabotage | result |
|---|---|
| neighbour-lane index `q+1 → 1` (`arm_q32_1x`) | **20 480 differ** = exactly the ¼ `q==3` lanes |
| rotation constant `18 → 6` (`arm_qrot_1x`) | **81 920 differ** (all lane-words) |
| shuffle source `j1 → j0` (`arm_q24_1x`) | **81 847 differ** |

Raw logs: `evidence/t15-sabotage-{a-neighbour-lane,b-rotation,c-shuffle-src}.txt`.
All three reverted; the committed file passes 12/12 pairs with `0 differ`.

### 3.6 A false claim this session nearly shipped, and the fix

The first build of the printout computed `best` over all candidates against
`arm_x32_shift` — the **1-deep** reference — so a candidate running 8-deep won
by construction. It printed
`VERDICT: a T15 arm clears the 5% gate -- port it and measure production.` and
awarded the win to `arm_q32_8x`/`arm_qrot_8x`; `arm_q32_8x` *is the unchanged
shipping map*, so the "port" would have been a no-op that looked like a +7-11%
layout win. The gate is now read at matched ILP and only over arms that produce
the shipping values (diagnostics are labelled and cannot win);
`evidence/t15-run5.txt` carries the corrected print, and `run1-4` keep their raw
arm numbers with that single line superseded by `t15-medians.txt`. Note the
generalisable lesson: **any "X% faster" that compares a candidate at ILP 8 with a
reference at ILP 1 is a loop-shape measurement wearing a map's name.**

### 3.7 What was deliberately not done

No packer change, no kernel change, no production-shape A/B, no 256-token chat
A/B: no candidate passed the gate at matched ILP, and the only arms that cleared
it were the shipping map at higher ILP (T10's axis, rejected). Had a repack won,
the cost would have been a tile reorder in `crates/engine/src/exl3.rs` plus the
index arithmetic in `linear_repacked.metal:4145-4176`, a full 411-tensor repack
of `Gxma-repacked`, and fresh digests for every oracle — the box was at 1.4-1.5
GiB top-unused with 1910 MiB swap for the whole session, so a model-loading A/B
would not have been trustworthy anyway (0.4-1.5 GiB unused, ~1.9 GiB swap).

**To re-open this axis, bring a mechanism, not a map.** The measurable facts are:
(i) the coalesced ceiling is 211-214 GB/s and the shipping layout reaches 96.9-98.6%
of it once 8 loads are in flight; (ii) production is already at 199.7-205 GB/s;
(iii) removing requests costs more than it saves and the duplicates are free;
(iv) a warp shuffle is dearer than a quad shuffle (q32_s2 −15.5%).
The remaining headroom in this probe is 8-11 GB/s and it is *latency/ILP-shaped*,
i.e. it belongs to T10, which the user closed.

## Session block 4 (2026-10-18): T6-B — uint vector width does not improve decode

Copilot round 4 suggested rewriting the MCG uint4 multiply/mask/XOR as two
independent uint2 operations, preserving per-component uint32 arithmetic and all
subsequent half and float operations. Added a matched model-free arm to
`crates/engine/examples/alu_boost.rs`; no production file changed.

The release example built successfully. `scripts/gpuq status` immediately before
the run: no holder, queue 0, 3.5 GiB top-unused, 1854 MiB swap. The 256 MiB model-
free probe ran 9 interleaved rounds per arm. `arm_x32_decode` vs
`arm_x32_decode_u2` matched all 81,920 output lane words (0 differ). Throughput
was 164.4 vs 163.6 GB/s, medians 1.633 vs 1.640 ms; ranges overlapped at
1.552-1.779 vs 1.548-1.704 ms. No ≥2% benefit; candidate rejected and not
ported. Swap remained 1854 MiB after the run.

Evidence: `evidence/t6b-u2-lowering.txt`. Exact commands:

```sh
cargo build --release -p kaplumba-engine --example alu_boost
scripts/gpuq status
scripts/gpuq try -- ./target/release/examples/alu_boost
```

The Copilot suggestion is a useful hypothesis generator, not a performance
result; the emitted component-width form did not move the probe. T6-B does not
advance end-to-end throughput toward 18 tok/s.

## Session block 5 (2026-10-18): T6-C — float4 construction spelling is neutral

Added two matched MSL arms to `alu_boost`: the existing nested
`float4(float2(s01), float2(s23))` form around `dot`, and an explicit scalar
`float4(s01.x, s01.y, s23.x, s23.y)` form. Both use identical half2 results,
the same activation vector, and the same dot intrinsic. The release example
built; the model-free 256 MiB probe ran 9 interleaved rounds per arm. All 81,920
output lane words matched. Nested form measured 163.9 GB/s (1.638 ms,
1.585-1.746); scalar form 163.3 GB/s (1.644 ms, 1.577-1.673), 0.4% lower with
overlapping ranges. The coalesced control varied 9.3% during the run, so this is
a negative screen only; no production edit and no model load. Evidence:
`evidence/t6c-dot-construction.txt`.

## Session block 6 (2026-10-18): T6-D — no multiplier-free exact identity

Copilot round 5 inspected exact arithmetic forms for
`x * 0xCBAC1FEDu`, `& 0x8fff8fff`, and the XOR. Its only simple reduction is the
low 12-bit identity `0xFED == -19 (mod 4096)`, which replaces one multiplier
with shifts/subtracts and does not produce the retained high field. Splitting
the constant leaves multiply/carry work for the high field; `mulhi` moves rather
than removes the multiply; overlapping-window recurrence is the rejected rolling
product. No candidate plausibly reduces multiplier-pipe issue, so no arm or
production edit was justified. Summary: `evidence/copilot-round5.txt`.

T6 overall is now closed as an evaluated axis, **not as a satisfied performance
requirement**: `extract_bits` is exact and neutral in a recovered-window chat
A/B; uint2 lowering and scalar dot packing are each exact and slightly slower
inside overlapping ranges; no exact constant-multiply reduction survived review.
R3's ≥15% issue reduction was not achieved. The acceptance tasks remain open.

## Session block 7 (2026-10-18): T2 probe preflight is invalid on current harness

Attempted the existing real-weight `perf_probe_head_vs_layers` probe before
building a new ALU-free arm:

```sh
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-repacked" \
  scripts/gpuq try -- cargo test --release -p kaplumba-engine \
  --test perf_probe_head_vs_layers -- --ignored --nocapture
```

The GPU queue was empty with 3.1 GiB top-unused and 1854 MiB swap before the
run. The probe is **not usable for the T2 bound** in its current state:
`ctl:down shape @3bpw` reported 97.6 GB/s while its isolated microbench printed
199.3 GB/s; the 6-bpw down control was 67.9 GB/s. The actual head production
dispatch then failed its live-output guard (`262144/262144 non-zero, 131072
untouched`), and the intentionally stale head-vs-layer rate assertion also
failed (3-bpw/6-bpw head bandwidth ratio 1.649). These contradict the probe's
own timing controls and its header's documented stale premises, so none are
accepted as a baseline or an ALU-free bound. The three other control tests
passed. After the run the queue was empty, top-unused 6.1 GiB, and swap remained
1854 MiB.

T2 remains open. Before using this harness, repair the production-entry output
shape/guard and remove only the already-refuted ratio assertions, then establish
an interleaved stable baseline; do not cite this run's 97.6 GB/s.

## Session block 8 (2026-10-18): T2 model-free matched-ILP decode screen

Extended `crates/engine/examples/alu_boost.rs` with `arm_x32_decode8x`, which
uses the same two-word window, 8-tile loop, loads, tile order, and threadgroup
configuration as `arm_x32_8x`; the only difference is MCG decode versus field
extraction and integer accumulation. Added same-round ratio reporting because
the global control drifts substantially between rounds.

Two usable `scripts/gpuq try -- ./target/release/examples/alu_boost` runs, each
with 9 paired rounds, measured decode/extraction-only medians of 1.076x and
1.052x; combined median across 18 paired ratios **1.062x**, paired range
0.908-1.200. Decode arm was 1.378 ms / 194.9 GB/s then 1.362 ms / 197.1 GB/s;
extraction-only arm was 1.276 ms / 210.3 GB/s then 1.270 ms / 211.4 GB/s. The
coalesced control drifted 12.4% and 16.1%, respectively. This corroborates a
modest decode cost at matched ILP but is still a 256 MiB synthetic stream with a
non-production grid; it does **not** establish R8's production-shape bound.

Evidence: `evidence/t2-model-free-decode-ab.txt`. The T2 production measurement
remains open and requires a valid 21504×5376 benchmark with real checkpoint
weights and a dequant-removed arm under the same schedule.

## Session block 9 (2026-10-18): source-extracted T2 production-shape probe

Added `crates/engine/examples/perf_probe_down_decode.rs`. It source-extracts the
verbatim `linear_gemv_ishizuki_k3_colmajor_2col_sk2` body from
`linear_repacked.metal`, asserts exactly 14 `accumulate_mcg_32` call sites, and
builds a renamed sibling using a `accumulate_raw_32` helper. No product MSL or
Python generator was edited. `cargo test --release -p kaplumba-engine --example
perf_probe_down_decode` passes, including fail-first sabotage: renaming one of
the target kernel's calls returns `expected 14 production accumulate calls,
found 13`. The source-extracted production pipeline matched the actual shipping
`LinearKernels` pipeline bit-for-bit on all 10,752 fp32 split-K output values.

First no-dequant helper (8 `uint`→`float` conversions) failed the run gate: 9-pair
median no-dequant 0.4652 ms vs production 0.3266 ms. The guard emitted no bound.
Replacing it with integer field sums + one conversion per dot passed on actual
checkpoint bytes. The benchmark reads only layer-0 `down_proj.trellis` (43.35
MB), then copies those exact bytes into eight distinct buffers; no full-model
load occurs. Two warmed 18-pair alternating-order runs measured production at
140.6/144.1 GB/s and no-dequant at 154.8/162.4 GB/s; paired median ratios
0.906x/0.913x. Per-arm spread is 1.35x–1.49x, while the paired ratio is stable
near 0.91x. Exact samples and commands:
`evidence/t2-production-shaped-screen.txt`.

Interpretation constraint: the data are real, but this is one 21504×5376 matrix
shape, not model-wide throughput. The printed tok/s arithmetic is an
extrapolation and is not the acceptance measurement. The paired ratio suggests
about 9% headroom from removing this kernel's MCG decode; it does not support an
18 tok/s ALU-only claim. `scripts/gpuq status` before the runs: 5.0 GiB
top-unused, no holder, swap 1854 MiB. The whole-shader dynamic compile failed because unrelated kernels need
`linear.metal` helpers; limiting the probe library to the shared helper prefix
plus the exact target kernel compiled successfully.

## Session block 10 (2026-10-18): T6-E cross-boundary funnel rejected

Copilot's suggested identity shares `B5=(A_hi<<5)|(A_lo>>27)` between the
`-5` and `-2` states: `(B5 & 0xffff)` and `((B5 >> 3) & 0xffff)`. A CPU-side
randomized check over 1,000,000 `u32` input pairs agreed with the original
expressions. That did not establish GPU-output equality: the temporary
`alu_boost` Metal arm failed its mandatory 81,920-lane-word comparison, with
81,821 output words differing from `arm_x32_decode`. The example aborted before
the timing phase. Root cause was not isolated; reject at the first gate rather
than interpret this as a possible win. Removed the temporary arm. No production
kernel changed. Release example test/build pass after cleanup. Raw gate result
and command: `evidence/t6e-cross-funnel.txt`.

## Session block 11 (2026-10-18): isolate T6-E's first output divergence

Copilot recommended writing the extracted fields before MCG/fp accumulation.
Amended the current spec as T6-F, added a temporary raw probe to `alu_boost`,
and used the same deterministic 256 MiB packed buffer plus the shipping ring
lane map. `scripts/gpuq try -- ./target/release/examples/alu_boost --t6f-only`
checked 81,920 lane records. The seven raw values (`A_hi`, `A_lo`, `B5`, old/new
`f_-2`, old/new `f_-5`) matched the CPU shipping-map reference. A second raw
stage compared the original/shared post-MCG `uint4` outputs and binary16 half2
sum bit patterns; all matched across 81,920 records.

Rebuilt the full candidate and ran
`scripts/gpuq try -- ./target/release/examples/alu_boost --t6e-only`. All
existing pairs passed, but baseline vs shared-funnel still differed in 81,821
of 81,920 final float words; first output word was baseline `0x43b5ce58`,
candidate `0x43b5cb60`. Thus raw fields, MCG decode, and half2 sums are not the
divergence. It occurs later in the repeated fp32 accumulation path; the exact
compiler/codegen cause was not isolated. The candidate remains unshippable under
absolute bit-exactness. No timing was run. Removed all temporary candidate and
diagnostic code; release example test/build pass after cleanup. At the GPU runs,
`gpuq status` showed 4.7-4.9 GiB top-unused, no holder, 1846 MiB swap; no model
was loaded.

## Session block 12 (2026-10-18): T6-G c1 predecode scheduling rejected

Following Copilot round 7, added a temporary `alu_boost` arm that computes c1's
original uint4 extraction + MCG decode before c0's half2 operations, while
leaving c0/c1 half arithmetic and the fp32 update sequence unchanged. Release
build/test passed. On the 256 MiB model-free buffer, 81,920 output lane words
matched `arm_x32_decode`. Sabotage changed candidate c1's first shift from 4 to
5; the equality gate failed with 81,920 differing words and the assertion
`arm_x32_decode vs arm_x32_decode_predecode_c1 is not bit-exact`. Restored the
shift and reran the exactness gate successfully.

Nine interleaved full-shape rounds measured baseline 1.571 ms median
(1.528-1.659), candidate 1.682 ms (1.545-1.724). Paired candidate/baseline time
ratios: `1.046, 1.096, 1.084, 0.988, 1.017, 0.977, 1.019, 1.099, 1.072`,
median **1.046x** (4.6% slower); the sequential control drifted 10.1%. No
repeatable improvement, no production edit. Removed the temporary arm. Raw
results and commands: `evidence/t6g-predecode-c1.txt`.

## Session block 13 (2026-10-18): T7/T8 safe-load gate and T11 handoff

Rechecked `scripts/gpuq status`, `top -l 1 -n 0 | grep PhysMem`, and
`sysctl -n vm.swapusage`: 4.7 GiB top-unused, 1846 MiB swap, no GPU holder.
This is below AGENTS.md §10's 14 GiB pre-load gate, so no full-model run was
attempted. Existing short/2k/4k snapshots in `spec/decode-18tps-sustained/`
are single runs (14.594/13.902/13.663 tok/s; 4k stopped at EOS after 160
tokens) and cannot satisfy T7/T8. Marked T7/T8 blocked until the measured
top-unused memory reaches 14 GiB.

Corrected stale T2/T11 wording: the 230.8 GB/s prior ablation number did not
reproduce in the actual-weight single-matrix probe; T2 observed a stable ~0.91x
no-dequant/production paired-time ratio but is not a model-wide tps ceiling.
Therefore the historical 17.7 tok/s arithmetic is not a current verified
ceiling. Current evidence, remaining authorized options, and unsatisfied goal
are summarized in `evidence/t11-current-state.txt`.

## Session block 14 (2026-10-18): Copilot round 8 exhausted pure-decode ideas

Asked Copilot for a new exact ≥2% MCG transform, excluding all screened options
and respecting no-pattern/no-table/3-bpw/absolute-bit-exactness. It concluded
none remains: each independent modulo-2^32 field multiply is load-bearing;
narrow partial products require carry reconstruction, c0/c1 funnels cover
different bit ranges, and half2 additions/float update order cannot be folded or
reassociated. It specifically declined an explicit partial-product probe as
larger arithmetic with no credible win. See `evidence/copilot-round8.txt`. No
code change or GPU run.

Fresh `scripts/gpuq status`: 4.6 GiB top-unused, 1846 MiB swap, no holder. This
remains below the 14 GiB full-model gate, so T7/T8 cannot run safely yet.

## Session block 15 (2026-10-19): current GPU gate recheck

Rechecked `scripts/gpuq status` before any model run: no live GPU holder, 1.4 GiB
top-unused, 8.9 GiB system active pages, and 1758 MiB swap. This is below the
14 GiB model-load gate; no model run was attempted. T7/T8 remain open. The
tracked T9 short/2k/4k snapshots are diagnostic only (14.594/13.902/13.663
tok/s; 4k stopped at EOS after 160 tokens), as recorded in
`spec/decode-18tps-sustained/tasks.md`.
