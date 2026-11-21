verdict: SURVIVES

killing fact (if KILL): none — exactness angle finds no output-changing case. fd/hint selection and prefetch removal change no byte the verifier reads; adaptive row count is provably distribution-exact (VerifyBudget.hpp:35-42 comment: "Verifying a prefix of the draft block is exact under rejection sampling, so the rows chosen never change the output distribution") — runtime/model/VerifyBudget.hpp:35-42

recomputed gain (physics angle): n/a (exactness angle).

what would prove it offline (if SURVIVES/UNSURE):
  1. Diff-review the change touches only `cacheable` bool at ExpertStore.cpp:1874 and the prefetch-issue call; assert offsets/lengths/staging/routes untouched.
  2. Run existing A4 acceptance-rule brute-force test (dev/tests/engine/verify_budget_test.cpp) enumerating verify prefixes 1..8: output distribution must match full verify.
  3. Assert greedy token sequence invariant to forced rows R=1..8 on saved cycles.jsonl; sampled same-seed must be run at FIXED rows (adaptive timing already varies shipped: splash-chat:37 AdaptiveSampled=1), else false failure.

notes:
  - I14 = GA2-01. It changes only: (a) prefill `cacheable=false` -> F_NOCACHE fd, (b) decode keeps F_RDAHEAD `cacheFile`, (c) drop 80.78 GB never-consumed prefetch; plus h/R timing levers. No quantisation, no expert skipping, no top-k/residual change.
  - Both fds read identical bytes for a given offset+length (WeightSource.cpp:150-193); `selectiveCached` counter only picks fd, not data. ExpertStore.cpp:1874 `cacheable = !speculative || expertReadsCacheable()`.
  - Only exactness coupling is timing -> row chooser: `VerifyBudget::observe(...,milliseconds,...)` fits a+b*R on cycle wall time incl. expert reads (VerifyBudget.hpp:17-20,103). Shipped binary already has adaptive sampled verify on (splash-chat:37), so this coupling predates I14; distribution-exact regardless of rows (VerifyBudget.hpp:35-42; sampling.metal:1648-1672 standard rejection resampling).
  - Greedy is token-identical under any verify prefix: accepted tokens are target-argmax matches, emitted prefix is same sequence, only commit cadence changes; stop handling in finish_acceptance (sampling.metal:1631-1641) cuts at first stop regardless of row count.
  - "Full overlap" (h=1) is a scheduling/timing change; exactness gate is buffer lifetime/synchronisation when issueing reads earlier (staging lanes + slot trace), an implementation-correctness check, not an inherent output change.
  - Real risk to flag to coordinator: a naive full-binary same-seed diff could FAIL spuriously because I14 shifts timing -> row choice -> commit cadence; exactness proof must be the acceptance-rule unit test + fixed-row regression, not an end-to-end sequence diff. Source w1-L08-inte:73-77 already flags this gate.
