# L12 (contrarian) — cache-aware proposal distribution: frame attack

Frame conclusions (all DERIVED from FACTS.md unless cited):
- Reweighting q is a **byte lever only**. It cannot touch G (32.73 ms/cycle fixed), R (4.84 GB/s) or overlap
  o≈0 (FACTS.md:131-133). Its only handle is B.
- To reach 24.4 at τ=2.055 you need ≤174 MB/token = a **63.3% byte cut** from 472.6 (DERIVED:
  2.055/24.4 s = 84.2 ms/cycle; −G 32.73 = 51.5 ms for SSD; B = 51.5·4840/0.699 = 356.5 MB/cycle
  → 173.5 MB/token; matches FACTS.md:144's 174). L12 is strictly ≤ Belady, and Belady's **46.3%** byte cut
  (472.6→254, FACTS.md:36-38) gives only 19.0–19.7 tok/s (FACTS.md:143). **No amount of q-reweighting can
  reach 24.4; its hard ceiling is ~19 tok/s and its realistic value is ≈0.**
- The killer number is FACTS.md:36-38 + :143 (Belady 19 tok/s < 24.4), not any acceptance detail.

---

### IDEA L12-A — Resident-biased q, honest strongest form (the one already killed; re-priced at 10.7 GB)
- lens / stance: L12 / contrarian (attacking the frame: this is the best version, still dominated)
- mechanism: DFlash emits ranked candidates per position with honest q. Re-rank candidates so those whose experts
  are resident get more q-mass (token→early-layer-expert table + live slot bitmap), then feed the *modified* q into
  `accept_sampled_lane` (`sampling.metal:1649-1672`, R0 verified in 44 notes:4-6) and the residual draw. Needs a
  read-only residency accessor in `ExpertStore::Impl` (private today — 44 notes:11). "Near-tie only" is the
  τ-preserving variant (NEXT-QUEUE.md:8); memory-zero by carving the table from the expert budget (03 spec:8).
- exact because: speculative sampling is exact for any q provided q is reported honestly in both acceptance and
  residual resampling (44 notes:6); greedy acceptance is token equality and ignores q magnitude, so greedy is
  untouched. This is the one part of the idea that is sound.
- memory delta: 0 MB (table carved from expert arena — 03 spec:8). No change to Cached Files, wired or swap.
- gain arithmetic (DERIVED from FACTS.md:14-15, :131-133, :36-38):
  - byte ceiling: L12 cannot save more bytes than perfect replacement (Belady 46.3% → 19.0 tok/s). Even BELADY
    + h=1 + R=6.69 − 12.4% unused prefetch = 23.1 tok/s (FACTS.md:142) < 24.4. L12 < Belady, so L12 alone
    ≤19 tok/s, realistically ≤13.
  - realistic byte cut from spec 44 notes:8-10: a token-only table covers ≤3 layers = ≤8.8% of draft-row misses
    = ≤6.5% of demand bytes ceiling, realistically ~2%. At b=0.02, frame gives +0.20 tok/s (12.08→) with ZERO
    τ cost; affordable τ loss before going negative is only ≤7.9% (DERIVED: solve 2.055x/(32.73+971·0.98·x·
    0.699/4840·1000) ≥ 11.879 → x≥0.921). Any bias larger than that loses. Net ≈ 0 ± 0.5 tok/s.
  - τ amplification: with o≈0, every τ point lost adds full G per token. V1 fixed3 measured the mirror image:
    +6% τ, +21 ms/cycle, +27% bytes, **−6.3% tok/s** (32 notes:18-24). More rows lost; fewer rows do not
    automatically win because τ falls.
- dead-list check: cache-aware candidate rescoring / residency-biased drafter — KILL (F8a-c.md:33: "NO-GO
  offline: required fields absent from every trace; upper bound ≤~2%"; F8a-b.md:8,54; SIXTY_SHORTLIST.md:122
  D14 = spec 44 KILL). **Changed condition (the only one):** the exact input spec 32 said was missing —
  "DFlash candidate lists and their logit margins (16 per position)" (32 notes:12) — now exists on disk:
  `draft_reference.bin`, 3,154 cycles × 7 positions × 16 candidates, raw logits + q (FACTS.md:104-106). This
  finally lets the τ cost be *priced offline* instead of waved at. It does **not** change the byte ceiling: the
  data has no candidate→expert map or decision-point residency bitmap, and `routes.jsonl`'s `inverse` is an
  oracle slot assignment (verified rows all have slots; non-verified rows all kNoSlot), not a residency-at-decision
  signal. So the kill is weakened only on "can't measure τ", not on magnitude.
- cheapest offline test: (1) from `draft_reference.bin`, for β grid compute τ loss of q→q_β with the exact
  accept rule; (2) from 44's r38 precise.bin bound, hold byte cut ≤2–6.5%; (3) plug into the frame model above.
  KILL if predicted net gain < +0.5 tok/s at any β (expected). Sabotage: set β to a large value and confirm the
  script's τ collapses. No model load.
- confidence: high that it cannot reach 24.4; low that it adds even +0.2 tok/s (bounded by Belady and by ≤2%).

---

### IDEA L12-B — The missed angle: q as a *verify-width* control, not a byte control
- lens / stance: L12 / contrarian (the one angle the byte framing hides)
- mechanism: the adaptive verify picks rows by E[accepted]/cost from a learned logistic acceptance model plus an
  online a+b·R cost (FACTS.md:75-76). A q that is more concentrated on the top candidate lowers that model's
  predicted uncertainty, so the SAME verifier may choose fewer rows — cutting both SSD bytes **and** GPU row work,
  which is a bigger prize than the resident-expert saving (GPU kernels 41 ms/cycle, 15 GB ledger — FACTS.md:42-43).
  This couples L12 to L25/L26/D and is the only way q-reweighting touches more than B.
- exact because: same as L12-A — q reported honestly; changing verify row count changes kernel shape only, so
  greedy identity must be re-tested and sampled exactness holds iff rows stay independent. Not yet proven; treat
  as a GUESS until the row-selection unit test passes (A4).
- memory delta: 0 MB (verifier bookkeeping already exists).
- gain arithmetic (DERIVED/GUESS): at 15 GB, all-rows 7.97 rows/cycle → τ 2.38 but 237 ms/cycle → 9.02 tok/s,
  vs prod 2.28 rows, τ 1.93, 112 ms → 14.63 tok/s (FACTS.md:29): more rows is a large net loss. If q-induced
  concentration could drop the adaptive row count by ~0.5 rows while holding τ, the D23/V1 slope (~27 ms per
  extra row including ~11 ms I/O, 32 notes:22) implies ~13 ms/cycle saved ≈ +1.5 tok/s — GUESS, and it assumes
  the verifier's acceptance model is miscalibrated (it is already fitted, so likely a wash). Still ≤ the ~19 tok/s
  byte ceiling, so not a path to 24.4.
- dead-list check: "wavefront verify" and "more verify rows / fixed3" both KILL (FACTS.md:119, 32 notes:24)
  because rows are shared per layer; the novelty here is changing row count *indirectly* via q, not aborting or
  forcing rows. No trace of that variant on the dead list; but "30 fixed_high prior" (+1.6% tg/s, spreads overlap,
  F8a-b.md:53) is the nearest measured neighbor and it did not change the default.
- cheapest offline test: extend the L12-A script to feed q_β into the verifier's row selector on the 15 GB cycle
  logs (`splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl`, FACTS.md:107) and report predicted rows/cycle,
  τ and bytes/cycle across β. KILL if predicted rows/cycle does not move by ≥0.5 at any β that keeps τ within 5%.
- confidence: low — the verifier already optimizes E[accepted]/cost, so q-concentration likely changes nothing.
