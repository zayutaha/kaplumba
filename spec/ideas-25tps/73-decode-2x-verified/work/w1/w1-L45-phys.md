# w1-L45-phys — compute-for-bytes trades, stance physicist (bounds first)

Read: WORKER-RULES, LENSES, spec, FACTS (all), the four sibling L45 reports
(`w1-L45-{arch,cont,inte,lite}.md`), and dead-list rows `w0-F8b-c.md:15,28,30`,
`w0-F8e-a.md:16,37`. Read-only; no model, no build, no edits outside this file.
Every arithmetic step below was re-run in `python3` and matches the stated result.

## 1. The bound (the main result)

**Frame** (FACTS:128-135, calibrated ±3.6%): `wall_cycle = G + B·(1−f)/R`, with
G = 32.73 ms/cycle fixed GPU+host, R = 4.84 GB/s effective SSD, f = 0.301 page-cache-served,
B = MB/token × τ. BASE B = 472.6 × 2.055 = **971.2 MB/cycle** (FACTS:14,15).

Sanity check: SSD term = 971.2×0.699/4.84 = 140.26 ms → wall 172.99 ms → 11.88 tok/s
(DERIVED; measured 12.19 at FACTS:12 — inside the model's calibration band, confirming
the frame is usable for bounds).

**Target** 24.4 tok/s = 40.98 ms/token = **84.22 ms/cycle** (τ fixed at 2.055). At today's
overlap o ≈ 0 (FACTS:133) the SSD term must fall from 140.26 to 84.22−32.73 = **51.49 ms**,
i.e. B ≤ 51.49×4.84/0.699 = 356.5 MB/cycle = **173.5 MB/token**. That is a **63.3% byte cut
at zero added compute** (DERIVED; FACTS:33,144 give the same 174 MB/token).

**Compute penalty is linear and steep.** Adding ΔG ms of recompute into G (which does NOT
overlap SSD today) changes the requirement to `cut = 0.633 + ΔG/140.26`, i.e. **+0.713 pt of
extra byte cut per +1 ms of added decode ALU** (DERIVED). So L45's compute is *only* free if
the overlap lever (h>0, lens C) lands first — otherwise every ms of "recompute" it adds
demands yet more bytes it cannot save.

## 2. Absolute ceilings of L45's two byte levers

Essentially 100% of decode bytes are expert reads: 409 routed/token × 0.48 miss × 2.405 MB
≈ 472 MB/token (FACTS:14,70). So L45 has exactly two exact byte levers:

- **Capacity lever** — spend ALU to store experts more compactly in the fixed 4.969 GB arena
  (2362 slots; FACTS:53) → fewer misses. *Hard ceiling*: even a perfect oracle (Belady 74.2%,
  FACTS:37,91) gives 409×0.258×2.405 = 253.8 MB/token → 32.73 + 253.8×2.055×0.699/4.84 =
  107.9 ms/cycle → **19.0 tok/s** (DERIVED; FACTS:143 same). To double slots losslessly needs
  ≈1.7 bits/weight, below the coarsest shipped format's 2.25 bpw (Q2_0 down) — the average
  expert already carries 2.08 MB / 4.915 M weights = **3.39 bits/weight** (DERIVED, FACTS:68,70),
  so no lossless 2× compaction exists. Ceiling < target.

- **Bytes-per-miss lever** — losslessly recode expert bytes on SSD, decode in the mandatory
  repack (FACTS:85; repack 2.59 ms/cycle, FACTS:43) → fewer bytes per miss. *Hard ceiling*:
  IQ3_S is ~7.83 bits/byte, i.e. at entropy (`w0-F8b-c.md:15`); best measured lossless cut is
  10.42% (scale/code split, `w0-F8e-a.md:37`), zstd 1.79–3.9%, xz 3.5%. At h=0, ΔG=0, a
  3.9/10.4/20/30% cut gives 12.3/13.0/14.2/15.7 tok/s (DERIVED) — the **63.3%** needed is
  6–16× beyond anything lossless. Ceiling < target.

**Unconditional L45 ceiling ≈19 tok/s (capacity oracle) or ≈13 tok/s (lossless coding), both
below 24.4. L45 alone cannot reach 2×.**

## 3. The realisable part (conditional)

L45 only matters *after* the overlap (h) and SSD-rate (R) levers land, where the byte
requirement collapses:

| arm (FACTS:138-145) | MB/token allowed for 24.4 | byte cut still needed from 472.6 |
|---|---|---|
| h=0, R=4.84, f=0.30 | 174 | **63.3%** (impossible losslessly) |
| h=1, R=6.69, f=0.30 | 392 | **17.1%** (above the 10.42% measured ceiling) |
| h=1, R=6.69, −12.4% wasted prefetch → 23.1 tok/s | — | **5.3%** last mile (DERIVED: need −4.74 ms of 88.87 ms SSD time) |
| h=1, R=6.69, f=0.45 | 499 | **0%** (already met; 472.6 < 499) |

So: if overlap lands and page-cache share rises, L45 contributes ~0; if overlap lands but f
stays 0.301, L45 is the conditional last 5–17% that closes the gap — the low end (5.3%) is
inside measured lossless headroom, the high end (17%) is not. **L45 is a conditional
finisher, never a primary lever.** Its compute must be placed in the SSD-wait window to be
free, and SSD busy % at 10.7 GB is NOT measured (FACTS:148).

---

### IDEA 1 — Lossless field-wise expert recode, decoded inside the mandatory repack (byte-per-miss)
- lens / stance: L45 / physicist — byte-per-miss branch; reported as *conditional finisher*, not a 2× path.
- mechanism: store gate/up/down on SSD as a lossless field-wise code (IQ3_S grid low bytes, ninth
  `qh` bits, sign bits, scale nibbles coded per field); decode to the **identical 110-byte block**
  inside `gguf_repack_group` (`gguf_repack.metal:195-207,224-239`) before the unchanged repack.
  One-off recoded file on SSD; arena stays decompressed. Physicist bound: the target ratio is set by
  measured field entropy (~7.83 bits/byte, `w0-F8b-c.md:15`), not a guessed "20%". The 2 spare
  high bits per IQ3_S plane word (bits 30-31, `quant_formats.h:233-244`) are the one *proved*
  redundant slice = 6.25% of that plane; more than that is GUESS until the entropy script runs.
- exact because: round-trip bit-identical decode → identical staged bytes → identical plane bytes →
  identical weights; greedy tokens and the sampling distribution cannot change. Prove by a
  bit-identity unit test over saved blocks, not by argument.
- memory delta: 0 GB footprint, 0 GB Cached Files (fewer bytes read). **Rule flag:** spec.md:18/31
  forbids a "change to ... compression format" — a lossless byte recoding preserves all weight
  values, but the coordinator must clear this reading before it is admissible.
- gain arithmetic: bound, not forecast. h=0 needs a 63.3% cut (DERIVED, §1); measured headroom
  3.9–10.4% (`w0-F8b-c.md:15`; `w0-F8e-a.md:37`) → 12.3–13.0 tok/s (DERIVED) — noise.
  h=1,R=6.69,f=0.301 needs 17.1% and the 23.1 arm needs 5.3% (DERIVED, §3). GO only as the
  final step of a stack that already has h and R; KILL standalone.
- dead-list check: zstd 3.9% / ~7.83 bits/byte (`w0-F8b-c.md:15`), xz 3.5%, scale/code split
  10.42% (`w0-F8e-a.md:37`), byte dedup ≈0% (`w0-F8b-c.md:15: only all-zero padding`), all killed.
  Changed condition: field-wise coding folded into the repack that already costs 2.59 ms/cycle
  (FACTS:43), not generic byte-level zstd. Direct-arena-read kill (`w0-F8b-c.md:28`) is not
  contradicted — repack is kept. But the proved 6.25% spare is the same order as the old
  "BF16 exponent packing → +190 slots" kill (`w0-F8b-c.md:30`), so no large gain is claimed.
- cheapest offline test: read ≤100 MB of expert blocks from the on-disk model (read-only, NO load);
  compute per-field Shannon entropy vs the 110-byte raw layout; require a round-trip bit-identical
  decoder; report achieved ratio r. KILL if r > 0.947 (cut < 5.3%) for the 23.1-arm case, or if
  decode ALU > ~2× the current repack cost. Sabotage: shuffle field order → script must show no gain.
- confidence: **low** standalone (information bound + two measured compressibility results cap it
  at ≤10.42%), **med** as a conditional final 5–13% after overlap lands.

### IDEA 2 — Reclaim the 2 unused IQ3_S plane bits, reinvest as arena slots (capacity lever, bound/kill)
- lens / stance: L45 / physicist — capacity branch; included to close the bound, not recommended.
- mechanism: repack IQ3_S planes 6.25% tighter (2 unused high bits/word) and unpack in the matvec
  (`FmtIQ3S::grid`, `quant_formats.h:235-245`); reinvest the saving inside the fixed 4738 MiB
  arena (2362 → ~2520 slots). Extra ALU is the compute; fewer SSD misses are the bytes.
- exact because: bijective bit repack/unpack, identical weights and matvec arithmetic.
- memory delta: 0 GB total; +~6.7% slots inside the same 4.969 GB arena (FACTS:53).
- gain arithmetic: +158 slots is a small fraction of the 21.1 pt LRU→Belady gap (FACTS:91).
  GUESS +2 pt hit → misses/token 409×0.47→~0.45, MB/token 472.6→~453 → B = 453×2.055 =
  930.9 MB/cycle → 32.73 + 930.9×0.699/4.84 = 167.2 ms/cycle → **~12.3 tok/s** (DERIVED;
  only +0.4 tok/s, matching the D30 "hit +5 pt, tok/s flat" null, FACTS:25). Note the sibling
  `w1-L45-inte.md:86` quotes ~20.9 tok/s because it omitted the ×τ step and treated 453 MB/token
  as MB/cycle — that figure is arithmetically wrong; the corrected 12.3 is the physics. Absolute
  ceiling stays 19.0 tok/s at oracle 74.2% (§2).
- dead-list check: BF16 exponent packing → +190 slots killed (`w0-F8b-c.md:30`; D01); 4464 slots
  = reverted 15 GB config (`SIXTY_SHORTLIST.md:125`; D26). Changed condition: reclaim the
  2.006 MiB slot's *own* unused high bits within fixed 4950M, not host BF16 — but 6.25% is the
  same order as the old kill.
- cheapest offline test: count unused high bits per word on a saved expert sample (expect 2/32);
  feed N≈2520 into `routes.jsonl` cache sim (FACTS:101); KILL if hit < +2 pt (matvec unpack cost
  unmeasured and could erase even that).
- confidence: **low** — small measured spare, derived ceiling below target; a bound closer, not a
  2× candidate.

---

**Verdict:** no L45-only path reaches 24.4. The unconditional byte cut required is 63.3% at zero
added compute, versus ≤10.42% measured lossless headroom (6× gap), and the capacity oracle tops
out at 19.0 tok/s. The only worthwhile use is Idea 1 as a final 5.3% (13.1% at f=0.301) byte cut
stacked on the already-required h/R/prefetch levers, with the compression-format rule settled
first. Idea 2 is a measured bound and should be logged as weak, not funded. Spend kill/stack
budget on L17/L20/L23 (overlap) and L01/L02 (capacity), not here.
