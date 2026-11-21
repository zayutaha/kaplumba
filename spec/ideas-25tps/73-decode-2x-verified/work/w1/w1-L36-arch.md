# L36 / archaeologist — speculative decoding for offloaded MoE (read-mode, no model run)

Archaeology summary: the engine has three speculative/offload mechanisms that are flag-gated or carry
15 GB-era numbers, and one family with no source hook at all. Tree drafts have **no** half-built code:
the draft is a single DFlash chain of 7 positions × 16 candidates
(`runtime/metal/abi/ExecutionGeometry.h:5,6,46`; FACTS.md:74), `grep -i tree|sibling|multi-candidate`
over `runtime/` finds only KV-cache tree and a read-deadline tree node, no verify tree kernel.
"unconditional tree verify / free-rider branches" was killed at 15 GB with **no number recorded**
(F8a-a:41-42; F8a-b:35), so archaeology offers nothing there. Below are the three records that do have
a concrete source hook.

All numbers below cite FACTS.md (committed 2ef948fa) or the engine tree at
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (HEAD dfcca31 per FACTS.md:11).

### IDEA 1 — Turn on the exact sequential sampled-verify rule (implemented, off by default)
- lens / stance: L36 cache-aware/exact verification; archaeologist (flag-gated mechanism, never tested at 10.7 GB).
- mechanism: `VerifyBudget::sequentialRows` computes a per-lane prefix length from the running product of
  acceptance probabilities and a threshold `(cost(2L)−cost(L))/cost(L)` (`VerifyBudget.cpp:126-148`), using
  the *online* cost table that already fits row cost from measured wall time including SSD misses
  (`VerifyBudget.cpp:218-241`, header `:18-24`). The GPU kernel is complete (`sampling.metal:1550-1562`).
  Runtime wiring exists at `Runtime.cpp:2722-2737`. Enable by adding
  `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1` to `splash-chat` ENGINE_ENV (one-line config change, no new code);
  it overrides the shipped argmax selection (`splash-chat:38`, `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`).
- exact because: the row count is a stopping time of the draft's own information — it reads only
  `confidence[0..position]` and a threshold from history, never a later proposal, another lane or a target
  output (`VerifyBudget.hpp:122-135`; `sampling.metal:1551-1558`). The engine source explicitly calls the
  current shipped argmax selection "not exact" and the sequential rule its exact replacement
  (`Runtime.cpp:2731`: "replaces the argmax over the block (not exact) with a per-lane stopping rule fixed
  by history"). Acceptance itself is the unchanged `u·q < p` with residual resampling
  (`sampling.metal:1649-1659`). So greedy tokens and the sampled distribution cannot change; this is an
  exactness repair first, speed second.
- memory delta: 0 MB. Same verify buffers, same 8-row tile, one scalar threshold per lane.
- gain arithmetic: BASE B = 971 MB/cycle, τ = 2.055, wall = 168.2 ms/cycle (FACTS.md:15). Speed model
  `wall = 32.73 + B(1−0.301)/4.84` (FACTS.md:131-132) gives 172.9 ms at B = 971 (within 3% of measured).
  Let x = fractional cut in verify rows (row bytes scale ~linearly) and δ = relative τ loss:
  `tok/s = τ(1−δ) / (168.2 − 140.2·x)`.
  x = 0.10, δ = 0 → 2.055/154.2 s = **13.3 tok/s (+9.2%)**; x = 0.10, δ = 0.03 → 12.9 (+6.0%);
  x = 0 → 12.19 (exactness only, no speed). x and δ are **NOT measured → GUESS**; the offline test below
  supplies them. The cost-derived threshold is higher at 10.7 GB than at 15 GB because the online table
  is fit to higher per-row wall time, so x should be positive here — but it may be near zero if the
  shipped argmax already picks the same count (both are cost-aware).
- dead-list check: closest dead = "verify-row truncation beyond production cap" (F8a-a:44), "sampled
  verify truncation" (F8a-b:37), "30 more verify rows / sampled cap" (F8a-a:89), all killed at 15 GB.
  Changed condition: those swept the *number* of rows at 15 GB; this flips a different flag whose row
  count is derived from a cost table now fit at 10.7 GB (52.0% hit, 2.56× bytes/token vs the 15 GB
  regime — FACTS.md:14,33), and which the source itself labels the exact variant. Not a re-proposal of
  the killed width sweep.
- cheapest offline test: replay `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (7×16 candidate
  logits + q, FACTS.md:104-106) through `VerifyBudget::sequentialRows` with `kSampledPrior`
  (`VerifyBudget.hpp:92`) and the BASE cost table; compare selected row count to the argmax kernel's
  (`sampling.metal:1575-1607`) on the same confidences → gives x. Recompute accept/reject with the
  existing `u·q<p` rule to get δ. Sabotage: set threshold to 0 → sequential must select the cap (unit
  test already at `verify_budget_test.cpp:603`), so the x signal must vanish.
- confidence: **med** — exactness is certain from source; the speed gain is unmeasured and could be zero.

### IDEA 2 — Re-open cache-aware proposal rerank: the 15 GB "acceptance unestimable" kill is now answerable at 10.7 GB
- lens / stance: L36 expert-aware drafting + cache-aware verification; archaeologist (a 15 GB-era kill whose
  stated blocker has been removed by new on-disk data).
- mechanism: DFlash already keeps 16 ranked candidates per position and a predecessor/successor score codebook
  (`DraftSelector.hpp:41-52`, `ExecutionGeometry.h:46`). Re-rank those existing candidates so proposals whose
  experts are arena-resident are offered first. The arena residency at each cycle×block is now in
  `69…/t3/oracle/routes.jsonl` (`inverse` = slot or kNoSlot, `verify_rows` 1–8, `weight_bits`,
  FACTS.md:101-103), and the candidate logits + q needed to recompute acceptance are in
  `draft_reference.bin` (FACTS.md:104-106). No retraining: only the ordering of existing candidates changes.
- exact because: speculative sampling accepts with prob `min(1, p/q)` for **any** proposal distribution q,
  including a residency-biased rerank of the same 16 candidates (`sampling.metal:1649-1659`, FACTS.md:77).
  Greedy keeps the current ranking, so greedy output is token-identical. At most the acceptance rate τ
  changes — never the distribution. This is an exact proposal-policy change, not a draftee replacement.
- memory delta: 0 MB — rerank reuses the existing candidate/unary buffers (`DraftSelector.hpp:16-22`);
  the offline residency scores live only in the analysis script.
- gain arithmetic: 15 GB replay found 87.1% of demand misses were on draft-row-only experts
  (`32-agy-r42-verify/implementation_notes.md:12`). At 10.7 GB, hit = 52.0%, reads = 196.5/token
  (FACTS.md:14), so demand misses ≈ 102.2 reads/token and draft-only misses ≈ 89.0/token (carrying over
  the 87.1% share — **GUESS**). If rerank avoids fraction y of those:
  bytes/token → 472.6 × (1 − 0.453y); y = 0.25 → 419 MB/token (−11.3%), B/cycle = 861 MB,
  wall = 32.73 + 861·0.699/4.84 = 157.1 ms → **13.08 tok/s (+7.3%)** at unchanged τ;
  if acceptance also rises 80.5% → 84.5% (FACTS.md:15), τ → 2.108 and tok/s → 13.42 (+10.1%).
  y and the acceptance delta are **GUESS**; a fall in acceptance must be measured, not assumed.
- dead-list check: closest dead = "03 expert-aware candidates" (F8a-a:9, PARTIAL/spec only), "cache-aware
  candidate rescoring" (F8a-b:9, KILL, oracle retention ceiling +3.5% < +5% gate), "32 V2 residency-biased
  drafter" (F8a-b:54, NO-GO), merged as 03 = NEXT2/7 = 27C = 32V2 = h4-I1 (F8a-b note 3). Changed
  condition, with numbers: (a) 10.7 GB hit 52.0% (FACTS.md:14) vs 15 GB LRU 75.0% (F8a-b:22)
  — a 23-point larger residency gap, so the +3.5% 15 GB ceiling does not transfer; (b) the exact reason
  for the 32 V2 NO-GO — "required fields are missing from every trace found: candidate logits/margins,
  per-draft accept/reject, residency at the decision point" (`32…/implementation_notes.md:13`) — is now
  false: the 10.7 GB routes carry decision-point residency and `verify_rows`, and draft_reference.bin
  carries 16 per-position logits + q.
- cheapest offline test: join `routes.jsonl` (10.7 GB arena state at the decision point) with
  `draft_reference.bin` (candidate logits + q); implement rerank, then (i) replay the expert union to
  measure miss reduction y and (ii) recompute `u·q<p` acceptance to measure τ change. Report
  bytes/token and tok/s via the FACTS speed model. Sabotage: replace residency scores with a constant →
  the ranking is unchanged and both y and the τ delta must collapse to 0.
- confidence: **med** — exactness is solid and the data blocker is genuinely gone; the gain is a GUESS
  until the offline join runs, and the accept-rate loss could offset the byte saving.

### IDEA 3 — Re-tune the 4000 µs lookahead wait at 10.7 GB (constant measured only at 15 GB)
- lens / stance: L36 cache-aware verification's prefetch half; archaeologist (a single timing constant with
  a 15 GB-era justification and a measured 10.7 GB waste behind it).
- mechanism: the lookahead's ranked prefetch waits at most `SPLASH_LOOKAHEAD_WAIT_US`, default 4000 µs
  (`ExpertStore.cpp:2356-2361`; `environmentUnsignedOrZero` returns 4000 when unset, `:270-272`), then
  falls back to `predictedExperts`. The comment justifies 4000 µs with a 15 GB run ("cutting reads by
  ~70 MB/token and running ~8% faster", `ExpertStore.cpp:2356-2357`), and the route precision/recall gate
  (recall ≥ 0.7, precision ≥ 0.8) was likewise set at 15 GB (`spec/splash-lookahead-partial/spec.md:14-15`).
  At 10.7 GB the provisional output is computed from only 52% resident experts (FACTS.md:14), so routes
  are noisier and land later; prefetch now consumes 383.50 GB of 650.76 GB read, with 80.78 GB (12.4% of
  all reads) unused (FACTS.md:13). Re-sweep the wait/gate against that measured waste.
- exact because: prefetch only — the provisional dispatches write scratch that the exact pass rewrites
  before reading (`ExpertLookahead.hpp:3-8`), and the shipped requirement already forbids any provisional
  value reaching the output. Changing the wait changes only which reads are issued, never tokens.
- memory delta: 0 MB (same lookahead rings; no new buffers).
- gain arithmetic: FACTS frame (FACTS.md:142): removing **all** 12.4% unused prefetch gives 13.2 tok/s
  at h = 0, R = 4.84, and 23.1 tok/s at h = 1, R = 6.69 (vs BASE 12.19). If re-tuning recovers fraction
  z of that waste: `tok/s ≈ 12.19 + z·(13.2 − 12.19)` at h = 0 (z = 0.25 → 12.44, +2.0%);
  the same z under the overlap scenario scales the much larger 23.1 lever. **DERIVED** from the FACTS
  frame; z is a **GUESS**, not a measurement. Alone this is small; its value is as a multiplier on the
  overlap family, not a standalone path to 24.4.
- dead-list check: closest dead = the prefetch/prediction family (FACTS.md:114: 05, 09, 11, 14, 36, 38,
  39, 46, 72 D30 — hit +5 pt, tok/s flat) and 38 logistic prefetch scorer (F8a-b:37). Changed condition:
  those changed *which* experts to prefetch at 15 GB; this re-tunes *when* already-issued prefetch is
  accepted, against a waste (12.4%, 80.78 GB) measured at **this** 10.7 GB config (FACTS.md:13), and the
  4000 µs constant itself was never re-swept here. Note overlap with L39 (15 GB-tuned thresholds) — the
  coordinator should de-duplicate before using this.
- cheapest offline test: from `routes.jsonl` compute arena residency at each decision point and count
  prefetched experts with no subsequent use (the 12.4% waste, decomposed by layer/depth); pair with a
  single `SPLASH_EXPERT_SLOT_TRACE` read_start/finish capture (FACTS.md:149) to see how often predictions
  land after 4000 µs. Gate: recover ≥3% of all read bytes offline. Sabotage: randomize the arrival
  timestamps → the wait threshold must stop affecting the unused-byte count.
- confidence: **low** — the 15 GB provenance is real, but the idea sits inside a heavily-killed family
  and its standalone gain is inside run-to-run spread; useful only as a documented multiplier.

No new-hardware, no quality-loss, no extra-memory, and no already-dead proposal is made without a named
changed condition above. No model was loaded, built, or edited.
