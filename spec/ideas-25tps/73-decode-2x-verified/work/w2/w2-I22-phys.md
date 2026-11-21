verdict: KILL

killing fact (if KILL): τ is self-canceling in the calibrated model, so I22's headline gains are arithmetically impossible. At h=0 the tok/s obtainable from τ alone asymptotes at 1000·R/(x·(1−f)) = 1000·4.84/(472.6·0.699) = **14.65 tok/s**, already below I22's own 14.8 claim for τ=2.5; at h=1 τ cancels EXACTLY (every τ → 14.65), so verify width is inert in the only regime that can reach 24.4. — model/frame.py:12-16, FACTS.md:131-133, FACTS.md:144-147; claim at work/w1c/IDEAS.md:30.

recomputed gain (physics angle): DERIVED via `python3 model/frame.py` + `from frame import tps` (output shown in helper log). Steps:
- BASE: x=472.6 MB/tok, τ=2.055, f=0.301, R=4.84 GB/s, G=32.73 ms → B=x·τ=971 MB/cyc, io=971·0.699/4.84=140.2 ms, wall=172.9 ms → 11.88 tok/s (≈12.19 measured).
- Wider rows raise B WITH τ: τ=2.5 → B=1182 MB/cyc, io=170.6, wall=203.3 → **12.29 tok/s** (not 14.8); τ=2.8 → B=1323 MB/cyc, io=191.1, wall=223.9 → **12.51 tok/s** (not 16.6). +22%/+36% τ buys only +3.5%/+5%. The 14.8/16.6 claims assume a FLAT cycle time (byte-neutral τ), which row-count changes cannot deliver.
- Measured confirmation: spec-30 all-rows τ 2.38 / cycle 237 ms / 9.02 tok/s vs prod τ 1.93 / 112 ms / 14.63 tok/s — τ +23%, cycle +111%, tok/s −38% (FACTS.md:28-29).
- h=1 proof of inertness: x_needed for 24.4 is identical for τ=2.055/2.4/2.8 (284/322/352/392 MB/tok across R=4.84…6.69) — τ contributes nothing. The "width cap interaction 20.3" is just h=1+R6.69 = 20.25 (frame.py single levers); Δτ adds exactly 0 at h=1 (w1b-GB2.md:11).
- Sub-variants: byte-priced width oracle ceiling +2.9% ≈ +0.35 tok/s → 12.54 (w1b-GB2.md:8, w1-L14-phys.md:8); miss-cost feature alone 1.55% (w1b-GB2.md:9); GF3-03 ~12.7 and BLOCKED offline (w1b-GF3.md:12); sequential flag 11.6 (−4%, w1b-GB1.md:15) / 11.57 at τ=1.8 (h=0), neutral at h=1; retire-explore ≤1.6–3.2% upper bound (w1b-GB2.md:9). All ≪ 2x.

what would prove it offline (n/a, KILL): falsifier sketch: (1) join 10.7 GB `SPLASH_EXPERT_SLOT_TRACE` active-row count to τ and bytes/cycle; (2) show a width with Δτ≥+20% at Δbytes/cycle<+5% (byte-neutral); (3) needs candidate→expert map (NOT in saved routes.jsonl, w1b-GF3.md:12) + per-bucket verify trace (NOT FOUND, FACTS.md:48).

notes:
- Core error inherited from W1: hold ms/cycle fixed while raising τ; every I22 mechanism changes row count, which moves bytes/cycle in the SAME direction as τ.
- The only byte-neutral τ lever (multi-candidate RRSw) is I21, a separate idea — do not credit its gain to I22.
- P0 MEASURED 87.3% SSD busy at 4.25 GB/s, 742 MB/cyc physical (FACTS.md:160): bytes/cycle, not τ, sets wall; wider verify only adds physical bytes.
- Sequential flag's real role is exactness repair (+4.9% rows ≈ −4%), a cost not a gain (w1b-GB1.md:15, w1b-GF2.md:9).
- GF2-03's optimistic 13.1 arm also assumes bytes fall while τ stays flat — the same inconsistency when applied to row trimming.
- CONFLICT-OF-INTEREST note: I22 is the merged "only surviving verify idea" (IDEAS.md:30/89/91/137); KILL here is on physics only — a per-cycle byte/τ trace could reopen the byte-priced-width sliver, but its oracle ceiling is +0.4 tok/s, never 2x.
