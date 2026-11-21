# PLAN-BEST-EXACT — spec 73 T13 (2026-11-21)

## Verdict

**NO-GO for 2x (24.4 tok/s) at ≤10.7 GB with no quality loss.** Written kill evidence:
- The SSD runs at ~90% of its real ceiling (FACTS §SSD-corrected: 4.25 GB/s live vs 4.5–4.8 GB/s for this read mix).
  The rate family is capped at +6–12%.
- Bytes per cycle are pinned by cache capacity. The joint oracle, with BOTH tiers Belady at today's capacities, gives
  361.7 MB/cycle = 22.0 tok/s, which is below 24.4 (`work/r3/r3-b.md:52`). Reaching 24.4 also needs the 10.7 ms
  cycle-seam idle removed. That idle is GPU/command bound and not fillable by exact reads (`work/r2/r2-b.md`:
  0.17 ms exact-feasible).
- Every realisable policy captures ≈0 of that oracle:
  - admission (r3-a1/a2);
  - msync-steered replacement (r4-a1/a2);
  - six predictor families (r4-c1..c6).
- The horizon oracle shows why. A guesser that sees 1 cycle ahead perfectly gives 14.5 tok/s, and every measured
  short-range signal sits below break-even (`work/r5/r5-a2.md`).
- Small or zero: pool rebalancing (320-slot engine floor, r2-a); memory reshuffle (r2-c); seam prefetch (r2-b);
  compression (spec bars it, ≈0.7% ceiling).

**User decision 2026-11-21:** keep every rule and build the best exact gain at 10.7 GB. The rule-bend options and their
costs were shown (from r3-b and c1-a):
- +1 GB with perfect prediction gives 25.4 tok/s;
- +5.5 GB with today's policy gives ~19.7;
- a lossy option was also listed.

## Forecast (r4-b `stack.py`, P0 ledger)

| stage | lever | LOW | HIGH | evidence |
|---|---|---|---|---|
| S0 | today | 12.19 | 12.19 | P0 (needs the Gate 0 re-check) |
| S1 | E: expert-major layout of experts.bin | 12.88 | 13.12 | P1b MEASURED FAR/NEAR on the real file, rate ×1.065–1.088 |
| S2 | R: arena victim prefers page-cache-resident experts | 12.88 | 14.14 | c1-a bound; live replacement history ≈0 |
| S3 | I21: stop-on-non-chain multi-candidate verify | 12.88 | 15.20 | DERIVED on estimate cells; exactness proof first |

Central ≈14.1 tok/s (+15%). Only S1 has a measured gain.

## Gates and stages (Sonnet implements; the coordinator verifies; one model process via gpujob.py only)

**Gate 0 — baseline re-check.** Today's untraced BASE was 11.22 vs 12.19 earlier (n=1, newer binary).
- Run BASE ×3 at the guarded 10.7 GB config (`--expert-memory 4950M`, assert_config.sh).
- Every later pilot gate compares against this median, not against 12.19.

**Stage 1 — expert-major layout (E).** No engine change is expected:
- The engine already reads through `SPLASH_EXPERT_PACKED` (`.bin` + `.idx`, src offset → packed offset,
  `ExpertStore.cpp:303-330`). Today's file is tensor-major (`69 bench/rebuild_packed_experts.py:47-52`).
- S1a (pre-code gate): re-run P1b with the NEAR1 arm fixed (3 separate ~0.7 MB F_NOCACHE preads, adjacent).
  Require NEAR/FAR ≥ 1.06, with SABOTAGE ≈ FAR.
- S1b: write the repack tool in the spec bench dir (offline tooling, like spec 69's builder):
  - repack IN PLACE, block by block. Block b's 3 tensors are contiguous (0.77–1.11 GB per block; the .idx is monotonic and 16 KiB aligned,
    VERIFIED 2026-11-21). Transpose them to expert-major using a ≤1.2 GB journal file;
  - it is crash-safe and resumable;
  - write a new `.idx`;
  - disk check: 38 GiB free < 51 GB, so a full copy does NOT fit.
  - Verify: SHA-256 per projection equals the bytes at the old offset, for all 48×512×3 projections.
  - Keep a rebuild path from the GGUF (`splash-iq3`) as the rollback.
- S1c: live pilot. ABAB ≥ 3 pairs (old layout vs new), sampled multi-turn tg4 scenario, plus the exactness suite.
  Memory gate: phys_footprint, wired, Cached Files and swap must not rise.
  Pass: live gain ≥ 70% of LOW (+0.48 tok/s over the Gate 0 median). Otherwise stop and re-plan (R8).
- Optional S1d: `SPLASH_PACKED_MERGE` on/off A/B. P1 says merged reads buy nothing; measure, do not assume.

**Stage 2 — resbias victim rule (R).** Only after S1 passes.
- Change: a flag-gated victim tie-break in `GlobalSlotPool.hpp:306-340`.
- Gate on BYTES first: a traced A/B must cut physical MB/cycle by ≥ 43 MB (70% of the 61.8 bound).
  If it fails, KILL without iterating.

**Stage 3 — stop-on-non-chain verify (I21).** Only after S2 is decided.
- First prove it: an accept-rule unit test against brute-force enumeration, plus a same-seed sampled regression.
- Pilot gate: τ lift ≥ +5.25%.

## Open questions — RESOLVED 2026-11-21: (1) Python repack tool OK; (2) in-place OK. Were:
1. If the expert-major layout ships, the installer must produce it. Is offline Python tooling OK for the repack (as
   spec 69's builder was)? Or must it be Rust/C++ per AGENTS §8?
2. A repack rewrites the only copy of experts.bin in place, with the GGUF rebuild as rollback (~1 h). Is that
   acceptable?
