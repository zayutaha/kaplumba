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
