# Round 3: the multiply is 1/3 rate, so where is the rest of the step?

Short brief. Answer in **30 lines or fewer**, ranked, no prose padding. **Do not edit
files and do not run anything** — give mechanisms and the one measurement that would
falsify each. You may read `crates/kernels/src/attention.metal`,
`crates/engine/src/decode_profile.rs`, `crates/engine/src/model.rs`,
`crates/engine/src/linear.rs` if you need structure.

## What your earlier rounds produced (for your calibration)

* Round 1 rank-1 (rolling product) — **rejected by measurement.** New arms show the
  integer multiplier is **29.8-30.7 G warp-instr/s** while int add is **102.4-102.8**
  and mask+xor **108.5-110.1** (32 lanes; medians of 2 interleaved runs). The
  multiply is ~3.4x an add, flat from 16 to 32 chains. Per 8-code call the decode's
  8 multiplies cost ~27 int-op equivalents ⇒ the multiply is ~45 % of the decode's
  pipe time and a *value-identical multiply-free decode* is worth only ~5 %
  (15.67 → ~16.5 tok/s).
* Round 2's in-`A_hi` half (`extract_bits`) is implemented, bit-exact proven
  (0/5376 diffs, sabotage-verified). Its cross-boundary half is **not implementable**:
  the lane's `sh0 = (24·lane + 755) mod 32` takes all four values inside every warp,
  and the bit-exact reduction order pins each lane's tiles, so no per-class branch
  can be uniform.

## The two numbers that bound everything

* Step today: **63.079 ms** = matvec **58.73 ms** + non-matvec **4.48 ms**;
  12.0552 GB of weights per token ⇒ **205 GB/s** aggregate.
* The ALU-free ablation bound (dequant removed, production shape, ring indexing) is
  **230.8 GB/s**; the coalesced stream ceiling is **214-253 GB/s** depending on the
  arm. So even with a zero-cost decode, the step is 52.2 + 4.4 = 56.6 ms = **17.7 tok/s**,
  and 18.0 tok/s would need 235 GB/s — above the ablation bound itself.

## The question

Two targets, in priority order:

1. **The 4.48 ms non-matvec slice.** At the short-context operating point the
   sliding-window attention's own DRAM requirement is ~0.12 ms/token
   (~60 layers × 61 keys × 8 KV heads × 256 dims × 2 tensors × 2 B ≈ 30 MB), so the
   attention path runs **~33x above its bandwidth bound**. It is not bandwidth-bound,
   it is overhead-bound. Read the code and rank the bit-exact ways to get that time
   down: launch/grid shape, per-layer syncs, redundant KV re-reads or re-conversions,
   RoPE/norm recomputation, dispatch count per token, small-grid occupancy. For each:
   the mechanism, why it cannot change a value, and the cheapest measurable
   falsification (prefer one that does **not** need the 12 GB model loaded).
2. **Closing the 230.8 → 253 GB/s gap** (or the 205 → 230.8 gap) by any means that is
   **not** a load-pattern/layout/on-disk change — the user has explicitly forbidden
   that axis, so if the honest answer is "nothing", say so in one line.

Standing constraints: bit-exact (byte-identical digest, no reassociation, no ULP
waiver), no lookup tables/codebooks, no speculative/draft/MTP/lookahead, no n-gram or
retrieval, no KV quantization, no change to the 3.0 bpw weights, no Python.
