# L13 — bytes spent on rows that end up rejected — physicist (`w1-L13-phys`)

## Bound first (the most this lens can give, from FACTS)

All inputs are FACTS.md (committed 2ef948fa). Frame used: `wall_cycle = G + B(1-f)/R`,
`G = 32.73 ms/cycle`, `R = 4.84 GB/s`, `f = 0.301`, `τ = 2.055 tok/cycle`, `B = MB/tok × τ`
(FACTS.md:128-132). BASE `B = 971 MB/cycle`, wall 172.9 ms, 11.9 tok/s (model) vs 12.19 measured
(FACTS.md:14-15) — model within ~3%.

**What fraction of work produces rejected rows?** FACTS.md:13,15: drafted 875, accepted 704,
670 cycles ⇒ drafted 1.31/cycle, accepted 1.05/cycle, rejected 0.26/cycle. Each cycle also commits
one anchor token (1.05 accepted drafts + 1 anchor ≈ 2.055 = τ, FACTS.md:15). So the work that
produces expert reads is 1 anchor + 1.31 drafts = 2.31 token-equivalents/cycle, of which
0.26/2.31 = **11.3% is rejected (DERIVED)**.

**Hard ceiling:** even if EVERY byte serving a rejected row vanished at zero cost,
`B → 971 × (1 − 0.113) = 862 MB/cycle` (DERIVED).
`wall = 32.73 + 862×0.699/4.84 = 157.2 ms` → `2.055×1000/157.2 = 13.07 tok/s` (DERIVED).
That is **+7.2% over 12.19, not 2x**. To reach 24.4 tok/s (wall ≤ 84.3 ms/cycle) by this lever
alone needs `B ≤ 357 MB/cycle`, i.e. **63% of all bytes must be rejected-row bytes** — impossible,
because rejected drafts are only 11.3% of committed+rejected work, and demand reads are only
267.26/650.76 = 41.1% of all bytes (FACTS.md:13). L13 alone is bounded at **≈13.1 tok/s**,
a ~1.9× shortfall against the 24.4 target.

Cross-check with the independent structural ceiling already measured: wavefront cancel gives
0.4–1.9 ms/cycle, hard ceiling 3 layers = 6.3 ms = 6.3% of a ~100 ms cycle
(`13-wavefront-verify/implementation_notes.md:19-26`). Applying 6.3% to `B`: 910 MB/cycle →
163.9 ms → 12.54 tok/s (DERIVED). Same order as the 11.3% token bound.

## MEASURED structural fact that kills the premise

Expert reads are the **union over verified rows at each layer**, shared by all lanes — not one
read stream per row. `13-wavefront-verify/implementation_notes.md:10-11`: "Exactly one demand read
wait per layer per cycle (RD block=0..47), so reads are shared across the block's lanes, not per
lane. This is the key structural fact: a rejected guess does not remove the committed token's
reads." FACTS.md:79 states the same: "Expert reads per layer are the union over verified rows.
Rejected rows' reads and compute are wasted." A rejection can only save the *marginal* experts
that no surviving row needs.

Full scan of `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (MEASURED,
28,416 = 592 cycles × 48 layer-blocks, FACTS.md:101; command: stream all `type:routes` lines,
`verify_rows[0]`, first `v` rows × 10 non-sentinel ids from `selected`, count set-union and
count-exactly-one):
- avg active rows/block = **2.966**; distribution (rows: count) 1:3840, 2:11568, 3:5808,
  4:2400, 5:1776, 6:1056, 7:672, 8:1296.
- avg union = **20.63 experts** of 512 (4.0%); avg "solo" experts (used by exactly one row) =
  **14.47**; **solo/union = 0.701**.
So ~70% of the union is row-specific, but low row overlap means a rejected row's avoidable share
is at most ≈1/v of the union, and only its cache-MISS portion costs SSD bytes (hit 52%, FACTS.md:14).
Expected avoidable fraction ≈ (0.195×(v−1)/v)×0.70 ≈ 9% of union expert reads (DERIVED, GUESS on
independence) — consistent with the 11.3% token bound, and far below the 63% needed.

## Why no idea record survives (the sub-mechanisms are all dead or already optimal)

- **ordering** — already done: row choice maximises `E[accepted]/cost(rows)` with a learned
  acceptance model (FACTS.md:75-76). Cost-min verify width measured 49.18→48.42 ms/token =
  **1.55% < 3% gate**, auto already ~2.28 rows (`w0-F8c-a.md:70`). Verify truncation already caps
  at 4 rows, 0% further gain (`67-decode-2x/discussion/01-codex-log.txt:35`).
- **lazy rows / cancelling rejected reads** — structurally impossible (union reads above) and
  already KILLED with numbers: wavefront 0.4–1.9 ms/cycle, ceiling 6.3%, gate ≥15% FAIL
  (`w0-F8a-a.md:19`, `13-wavefront-verify/implementation_notes.md:19-26`). Unconditional tree
  verify and free-rider branches KILL (+1–5%, `w0-F8a-a.md:41-42`). All-rows verify: 2× cycle for
  +0.45 τ, 9.02 vs 14.63 tok/s (`w0-F8c-a.md:28`).
- **two-phase verify** — acceptance needs the target's exact p at each position, which needs the
  expert reads being deferred; a cheap predictor that skips a row can change the sampled
  distribution. The one exact variant (defer trailing lanes until acceptance) is the dead
  wavefront. Related cache-side variant "speculative admission isolation" is KILL −3 to −13.5%
  because later-row experts get reused (`67-decode-2x/discussion/01-codex-log.txt:36`);
  "draft-guided retention" oracle ceiling only +3.5% (`:37`).
- **rejected-row arena eviction-first** (my candidate) dies to the same citation: later-row
  experts are reused, so evicting them loses more hits than it saves; replacement kills and
  Hawkeye +0.5 pt (FACTS.md:115) cap any policy at the Belady ceiling ≈19.7 tok/s (FACTS.md:36-38).

**No new condition has changed since these kills.** The 10.7 GB config makes it worse, not better:
fewer rows on average than the 15 GB 3-lane wavefront sim, and a tighter arena (capacity cliff at
~2064 distinct pairs, FACTS.md:92) makes evicting speculative rows' experts more costly.

## Output

Idea records: **0**.

Reason (physicist): the maximum this lens can contribute is +7.2% (≈13.1 tok/s) under the
generous assumption that 100% of rejected-token bytes are recoverable for free; the realisable
mechanisms (wavefront/lazy rows, ordering, two-phase) are each already killed with measured
numbers or are already in production, and the structural fact of union-per-layer reads means a
rejection cannot cancel the committed token's reads. There is no byte-level path from L13 to
24.4 tok/s. Useful combinations would have to come from other lenses (h/R/f in FACTS.md:144-147)
with L13 contributing at most a ~1–2% rounding error on top.
