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
