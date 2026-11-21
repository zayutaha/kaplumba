# L41 — sampling preset — contrarian report

## CONTRARIAN VERDICT: this lens cannot reach 24.4. Do not spend a live A/B on it.

The preset (T=0.7, top_p=0.8, top_k=20, presence=1.5, min_p=0) is fixed twice over: the metric is
defined with it (`spec.md:14`, `splash-chat:48-49`), and changing it changes the target distribution p,
which breaks distribution-exactness. It is not a knob. The only exact degrees of freedom it leaves are
(a) the proposal q and (b) how many verify rows we check. Both are already exploited and already killed:

- q alignment: "drafter-sampler-alignment | KILLED — engine already applies temp/top-k/top-p to q;
  presence-on-draft exists (SPLASH_DRAFT_MATCH_PENALTIES) and measured negative online; aligned-q offline
  +0.6% tau" (`67-decode-2x/discussion/01-codex-log.txt:104`). `SPLASH_DRAFT_MATCH_SAMPLER=1` is live
  (`splash-chat:37`); `SPLASH_DRAFT_MATCH_PENALTIES` is deliberately *not* set.
- row choice: shipped config already runs adaptive sampled rows (`SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`,
  `splash-chat:37`), ~2.3 rows/cycle (FACTS:15,28). A cost-min per-cycle width policy was measured
  offline at **1.55%** (49.18 → 48.42 ms/token), explicitly rejected, with "auto already runs ~2.28 rows,
  near the cost optimum" (`70-sixteen-at-10gb/ideas/SHORTLIST.md:45-50`).

**Which FACTS numbers make it impossible (arithmetic):**
1. In the calibrated frame `tok/s = τ / (G + B(1−f)/R)` and `B = MB/token × τ` (FACTS §Frame:128-131).
   Raising τ at fixed MB/token drives tok/s toward the asymptote `R/(MB/token·(1−f))`.
   With R=4.84 GB/s, MB/token=472.6, f=0.301 (FACTS:14,131): 4.84e9/(472.6e6×0.699) =
   **14.65 tok/s ceiling** (DERIVED). τ alone cannot reach 24.4, even at τ=8.
2. The empirical τ headroom is tiny and *negative-value*: all-rows τ 2.38 vs BASE 2.055 = +15.8%, but
   237 ms/cycle vs 168.2 → 9.02 tok/s vs 12.19/14.63 (FACTS:12,29). Adding rows to raise τ loses.
   Even if the +15.8% τ were free: 12.19×2.38/2.055 = **14.12 tok/s** (DERIVED).
3. Even an *oracle* proofreader that always picks the accepted candidate tops out below target: spec 68
   rescored top-16 oracle τ=3.901 at W=5 → **22.67 tok/s**, τ=4.679 at W=8 → 19.66 tok/s, under
   T(W)=62.35+21.95W ms (`68-draft-proofreader/evidence/t3/t3-report.md:6,50`); a real learned probe got
   16.64 vs baseline 16.81 tok/s (NO-GO, same file:7-12). The verify/sampling path has an oracle ceiling
   of ~22.7 @15GB — below 24.4 before any downside.
4. Waste actually removable here: rejected rows' reads are wasted (FACTS:79), acceptance 80.5% (FACTS:15),
   draft rows ≈74% of demand misses (`67-decode-2x/discussion/01-codex-log.txt:188`), demand 267.26 GB of
   650.76 GB total (FACTS:13) → ~6% of all reads (DERIVED). FACTS:141 maps −12.4% bytes → 13.2 tok/s, so
   ~−6% → **+0.5 tok/s** (DERIVED). This is the absolute byte-side value of perfect rejection-row triage.

**Angle everyone missed:** the framing mistake is treating "acceptance/τ" as a speed knob independent of
bytes. It is not — B = MB/token×τ couples them, so L41 must be judged on bytes/token, where its entire
remaining value is ≤~6% of reads (~+0.5 tok/s) and the already-shipped adaptive policy has taken most of
it. There is no L41 contribution to the ≥+100% speedup required; treat the lens as closed.

---

### IDEA A: Turn on the half-built sequential sampled stop rule (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED`) — the only untested exact L41 lever, and it is almost certainly worth <2%

- lens / stance: L41 / contrarian (attack: present the lens's one surviving mechanism, then show the
  frame kills it).
- mechanism: `VerifyBudget::sequentialRows` (`runtime/model/VerifyBudget.cpp:126-140`) verifies proposal i
  only while the running product of the model's acceptance probabilities from confidence[0..i] stays above
  `sequentialThreshold` (`VerifyBudget.cpp:142-148`), which is derived from the online cost table
  (`VerifyBudget.cpp:189-205,218-241`). The choice is fed to the GPU `draft_verify_rows` kernel via
  `DraftSelector::addVerifyRows` (`runtime/ops/DraftSelector.cpp:154-191`). It is flag-gated off: the flag
  is parsed at `VerifyBudget.cpp:99-100` but absent from `splash-chat:25-45`. Effect: low-confidence cycles
  trim to ~2 rows, cutting the union of expert reads (the binding ≤185 MB/token constraint), *not* raising τ.
- exact because: verifying a prefix of the draft block is exact under rejection sampling — stated verbatim
  in `VerifyBudget.hpp:43-46`; the stop time depends only on the draft's own confidence (a stopping time of
  draft information, `VerifyBudget.hpp:125-132`), never on target outputs or this cycle's draws. 1e6 synthetic
  draws gave 0 token mismatches for R-bounded verify rows including `remaining < R`
  (`70-sixteen-at-10gb/ideas/SHORTLIST.md:70-81`). Memory delta 0 MB — it changes the row count, not buffers.
- memory delta: 0 MB (verifyRows is an existing per-lane uint32; `DraftSelector.cpp:189-191`). Total stays
  ≤10.7 GB.
- gain arithmetic: the identical policy family (cost-min per-cycle width) was already measured at **1.55%**
  (49.18 → 48.42 ms/token; auto ~2.28 rows near optimum) and rejected (`SHORTLIST.md:45-50`). The 10.7 GB
  config raises per-row byte cost (472.6 MB/token ÷2.055 tok/cycle = 971 MB/cycle ÷~2.3 rows = ~422 MB/row,
  DERIVED from FACTS:14-15), so row trimming is *relatively* more valuable than at 15 GB — this is the one
  condition that could revive it. Capped by the perfect-waste-elimination bound: ~6% of reads → ~+0.5 tok/s
  → **~12.7 tok/s** (DERIVED), versus the 24.4 target. Even the oracle proofreader ceiling is 22.67
  (`t3-report.md:6`). No arithmetic path reaches 24.4.
- dead-list check: closest kill is `SHORTLIST.md:45-50` "REJECTED after small test — cost-min verify width
  per cycle (1.55%, below 3% bar, auto near cost optimum)" and `SESSION-2026-11-15-insights.md:45` "fixed3
  verify rows −6.3%, extra row ≈27 ms". Changed condition claimed: never measured at 10.7 GB (filed as
  GUESS, "no A/B at 10.7 GB", `70-sixteen-at-10gb/ideas/LOG.md:330-332`), where per-row bytes are higher.
  That is a real difference in degree, not kind, and cannot close a 2× gap. Also adjacent: resident-row gate
  ceiling +2.9% (`SESSION-2026-11-15-insights.md:46`).
- cheapest offline test: no model. Replay `~/.kaplumba/data/draft-proofreader/` `draft_reference.bin`
  (3,154 cycles × 7 positions × 16 candidates with proposal probabilities) through both the shipped
  adaptive policy and `sequentialRows` at the 10.7 GB cost table; compute E[rows], E[accepted], and distinct
  (block,expert) pairs per cycle from `routes.jsonl`. Kill if sequential does not strictly dominate on
  bytes/accepted — exactly the falsifier already written at `70-sixteen-at-10gb/ideas/LOG.md:331-332`.
- confidence: **low** — exactness is proven and the flag is ready, but the same policy family was measured
  at 1.55% and the oracle ceiling is 22.67; worst case it is pure complexity for <0.5 tok/s.
