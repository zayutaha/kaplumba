# W1 — L35 literature (exact MoE offloading) / archaeologist stance

Scope: literature offloading mechanisms that are half-built / flag-gated off / tuned for the 15 GB config in
`wt-59-t4i`, and what they would do at the shipped 10.7 GB config. Source tree:
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (HEAD dfcca31, md5-identical to shipped `splash`, FACTS:11).

Bottom line up front: **both learned expert-prefetch mechanisms from the L35 literature (MoE-Infinity / Fiddler /
Klotski-style prediction and cold-expert scoring) are fully coded in this engine but dormant, and both were already
built and killed on this hardware.** One cannot even load on the shipped model; the other was live-tested and
*slowed* decode. More fundamentally, the whole literature family is capped by perfect (Belady) replacement at
2362 slots: ≈19.0–19.7 tok/s (FACTS §What 2x requires:37-38, §Frame:143), well below 24.4. No L35 idea is a 2x lever.

---

### IDEA 1 — Learned next-block expert predictor (`SPLASH_EXPERT_PREDICTOR_ADMISSION`)

- lens / stance: L35 (exact MoE offloading — MoE-Infinity / Fiddler / Klotski-style learned expert prediction) / archaeologist.
- mechanism: `ExpertPredictor` is a rank-8 low-rank logistic ranker over current-block router scores that predicts
  the next block's experts (`ExpertPredictor.cpp:27-31,306-343`, horizon `kHorizon=1`), feeding
  `Impl::planCandidateAdmissions()` which nominates and issues speculative reads via `planAhead()`
  (`ExpertStore.cpp:2458-2504`). It is **fully built but flag-gated OFF**: default `false`
  (`ExpertStore.cpp:3777`), absent from shipped config (FACTS:10; `~/.kaplumba/bin/splash-chat:20-48`), and needs
  `SPLASH_EXPERT_PREDICTOR_SHADOW_DIR` + SHA-bound checkpoints (`ExpertStore.cpp:3805-3822`). Effective budgets are
  8 experts / 256 MB (`:3790-3793`) — sized for a larger arena.
- exact because: the ranker only adds speculative reads; it never changes target routes, routing weights, tokens
  or the sampled distribution (`ExpertPredictor.hpp:14-16`), and the cold-score sibling explicitly *unions* with
  today's predictions and never removes them (`ExpertStore.cpp:2540-2545`). Residence/timing changes, not outputs.
- memory delta: predictor checkpoints <4 MiB each × ~47 blocks ≈ <200 MB host (DERIVED from
  `ExpertPredictor.cpp:30,196-203`); default admission budget 256 MB comes out of the 4738 MiB arena. Loading 200 MB
  into the 10.60 GB idle footprint would breach the 10.7 GB cap unless budget/checkpoint residency is cut — negative
  for the arena at 10.7 GB.
- gain arithmetic: **cannot be enabled at all on the shipped model today**: active path accepts only quant 1/2
  (`ExpertStore.cpp:3810-3812`), while the shipped GGUF has no `general.file_type` key (MEASURED — parsed 67 metadata
  KVs of shard 1; `targetQuant=0` via `GgufTarget.cpp:53-54`), so load throws; no matching `.ckpt` is on disk
  (MEASURED: `find ~/.kaplumba -name '*.ckpt'` → 0). If fixed and trained, at k=10 the ranker recovered 61.53% of
  known cold-miss bytes at 54.75% precision (`splash-iq3-expert-prefetch-50tps/.../t4-predictor-cache-heldout-20261102/report.md`).
  Optimistically converting 30% of this config's 48% misses (GUESS) → hit 52%→66% → ~330 MB/token; frame
  (`FACTS:131-134`, G=32.73, R=4.84, f=0.301, τ=2.055) gives wall ≈131 ms/cycle → ≈15.7 tok/s (DERIVED). Even perfect
  Belady (74.2% hit) gives only ≈19.0 tok/s (FACTS:143). Both far below 24.4.
- dead-list check: closest kill = idea 38 logistic prefetch scorer, ABAB base 16.04 → 15.53/−3.2%, no-wait hit
  86.5% unchanged (`w0-F8a-a.md:99`), Markov predictor 79% recall at 128 candidates / 0 tok/s (`ideas-25tps/README.md:28-29`),
  token-table prefetch null (`w0-F8a-a.md:15`), learned-prefetch reranker A/B 14.69 vs 14.64 flat
  (`splash-sampled-tgs/evidence/learned-prefetch-bounded-ab.md:28-31`). Changed condition claimed: 10.7 GB has 52% hit
  vs 86.5% at 15 GB, so more miss headroom — but the 19.0 tok/s Belady ceiling and the unloadable gate kill it as a
  2x path regardless.
- cheapest offline test: replay the existing joined `t4-predictor-cache-heldout` candidate sets against this spec's
  `routes.jsonl` at 2362 slots under finite service; count demand-ready hits and bytes avoided (no model load). If
  simulated gain < ~3 tok/s, kill permanently.
- confidence: **low** — dormant, unloadable on shipped quant, checkpoint absent, family repeatedly killed at 15 GB, and hard-capped ≈19 tok/s.

---

### IDEA 2 — Call-level cold-expert scorer (`SPLASH_EXPERT_COLD_SCORE_CHECKPOINT`, cold-score-v1 / SCM1)

- lens / stance: L35 (exact MoE offloading — EdgeMoE/ExpertFlow-style cold-expert scoring to target the scarce cache) / archaeologist.
- mechanism: `ColdScorePredictor` is a *frozen* epoch-13 ranker: per-expert max over 8 producer router-score rows,
  `alpha·max + bias`, softmax over the pre-route eligible set, `p ≥ 0.05`, nominating up to 12 experts / 256 MB for
  the next demand block (`ColdScorePredictor.hpp:13-27,42-45`; `ExpertStore.cpp:2511-2569,3835-3842`). It is disabled
  unless `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` is set (default off, absent from shipped config). This is the more
  interesting archaeologist find because it gives a **whole-cycle-ahead** nomination window (unlike the 1-block
  ranker) — which is exactly what a small 10.7 GB arena would need.
- exact because: header states it "never changes routes, routing weights, tokens or the sampled distribution"
  (`ColdScorePredictor.hpp:15-19`); it only nominates speculative reads, and the runtime masks resident/in-flight/
  already-planned experts before admission (`ExpertStore.cpp:2523-2545`).
- memory delta: 256 MB speculative admission budget (default `ExpertStore.cpp:3842`) displaces arena capacity; SCM1
  checkpoint ≤4 MiB (`ColdScorePredictor.hpp:27`), but artifact `selected-cold-score-epoch13.scm1` is **NOT FOUND**
  on disk today (MEASURED — path cited in `splash-iq3-read-ahead-42-47tps/implementation_notes.md:430`; referenced
  live A/B in `splash-cache-efficiency-ideas/evidence/t2-five-theory-matrix-20261105/results.jsonl:7`). No net RAM
  saving; negative for the arena.
- gain arithmetic: it was **already live-tested at 15 GB and lost**: `pred-off` 9.8 tok/s, 221.6 MB/tok, unused
  prefetch 1.887 GB → `pred-on` 9.4 tok/s, 236.3 MB/tok, unused prefetch 3.727 GB
  (`results.jsonl:6-7`, MEASURED) — +14.7 MB/tok (+6.6%) and −4.1% speed. Transferring that +6.6% byte penalty to
  this config (472.6 MB/tok → 504 MB/tok, GUESS) and applying `FACTS:131-134` gives wall ≈182 ms → ≈11.3 tok/s, a
  regression from 12.19 (DERIVED). No path to 24.4.
- dead-list check: closest kills are 38 logistic scorer (`w0-F8a-a.md:99`), 05/09/11/14 prefetch family
  (FACTS:114; `w0-F8a-a.md:11,13,15,18`), 72 D30 (+5 pt hit, tok/s flat — FACTS:25). Changed condition: cycle-ahead
  lead time is more valuable with 52% hit than 70% — but its own live A/B shows the nomination precision (~24% strict
  miss recall, `splash-cache-efficiency-ideas/ideas.md:75`) buys mostly unused bytes, and a smaller arena magnifies
  that churn. No changed condition that reverses the kill.
- cheapest offline test: replay SCM1's 8-row scores on the saved route trace with a 2362-slot arena and count
  hypothetical hits vs extra speculative bytes; if extra bytes > avoided demand bytes (as at 15 GB), kill. No model
  load.
- confidence: **low** — directly measured to be slower, and its checkpoint is no longer on disk.

---

## L35 verdict

Every exact offloading idea in the L35 literature that this engine has implemented (learned prediction, cold-expert
scoring, bounded read-ahead, page-cache L2, shared pool + LRFU) is either already on or was built and killed; the two
remaining dormant predictors are gated off, one unloadable and one measured negative. The family-level ceiling
(Belady at 2362 slots ≈19.0–19.7 tok/s, FACTS:37-38,143) is below 24.4 tok/s by ~20%. **L35 contributes zero
surviving 2x ideas.** Literature-level gains would have to come from changing the quantisation/format or adding
hardware, both forbidden.
