# Spec 86 — implementation notes (handover log)

## 2026-11-23 — research and draft (no code, no model, no build, no commit)

- Spec drafted as DRAFT; §2 interview and §2.3 confirmation NOT done. Open questions Q1–Q7 in spec.md.
- Lever source: `spec/ideas-25tps/85-ssd-saturation/research/t1r-report.md` §4 rank 1 ("I21", +0.2 to +0.6 tok/s).

### Finding: the stop-on-non-chain rule has zero τ lift by construction (DERIVED)

- A non-chain candidate accepted at the first rejected position emits one token in the slot the correction would have
  filled, then the cycle ends. Committed count is 1 + accepted-prefix in both cases. Δτ = 0 at flat rows.
- The T7 lift (`spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md:30-41`: τ k=4 vs k=1 at W=2,
  1.7842 vs 1.7131) needs a continuation row for the candidate. That row is the extra bytes.
- Consistent with `spec/ideas-25tps/73-decode-2x-verified/work/w2/w2-I21-exac.md` (verdict KILL, "stop on non-chain
  accept ... collapses the gain"). The w2-I21-hist and w2-I21-phys verdicts (SURVIVES) did not separate the
  continuation term from the flat-row term. T1r §4 inherited the SURVIVES number.
- Byte-cost check (MEASURED inputs, spec 76 evidence/report.md): τ per MB at shipped adaptive = 2.269/746.7 =
  0.00304; one extra row ≈ 196 MB ⇒ break-even +0.60 τ. Best one-row continuation +0.071 τ ⇒ ≈ −18% (DERIVED,
  upper bound). Killed on bytes too.
- Caveat: this is counting from the rule as described in T7 and the RRSw note; T0.2 must check it on the dataset.

### Where the code is (wt-85-ssd, branch agent/85-ssd @ 9315894; read-only look, no edits)

- Draft: 7 proposals, 16 candidates: `runtime/metal/abi/ExecutionGeometry.h:5-6,46`.
- Candidate output: `draft_select_dflash` `runtime/metal/kernels/decode/sampling.metal:1359`.
- Verify rows: `VerifyBudget.hpp:77` (kSampledMaxRows = 4), `:118-127` env, `:133` sequentialRows, `:150`
  shouldUseAdaptiveRows; env parse `VerifyBudget.cpp:85,108,125-134`.
- Acceptance: `sampling.metal:1612` sparse_lookup, `:1631` finish_acceptance, `:1649-1672` accept_sampled_lane
  (single chain candidate, `uniform*q < p`), `:1839` decode_accept_dflash, call `:1860`.
- Uniform layout: `runtime/metal/abi/Sampling.h:13-20`; `TargetVocabularyRow` `:86-91`.
- Runtime: `Runtime.cpp:575` verifyBudget, `:2718-2760` row choice, `:2897` encodeBatchAcceptance, `:2946-2956`
  encodeVerifyCommit, `:3046-3056` accepted count, `:3071-3090` label feed, `:3150-3162` end drafts.
- Sampled-row cap test (`draft_verify_rows` `sampling.metal:1537`) reads `params.maximum` per lane.

### Environment facts

- `~/.kaplumba/dev/wt-70-t7` and its `out/` no longer exist (dev dir lists prefill-corpus, splash-exact, wt-59-t4i,
  wt-77-draft, wt-85-ssd, wt-stack). The T7 script must be rebuilt (T0.1).
- Offline data present: `~/.kaplumba/data/draft-proofreader/{draft_reference.bin, chunk-00000.bin, index.json,
  proofreader_probe.pt}` (checked 2026-11-23).
- Spec 73 `work/` and `evidence/` are deleted in the working tree; read them with `git show HEAD:<path>`.
- wt-85-ssd has an uncommitted change to `runtime/model/ExpertStore.cpp` and untracked `out/`, `WORKER-RULES.md`
  (from `git status`). Do not build from that tree without checking.

### Dead ends (already recorded elsewhere; do not re-propose)

- Tree / sibling rows: D15 union 21.8 → 45.5 experts, +0.5–0.6 GB/cycle (spec 73, `work/w0/w0-F8d-a.md:19`).
- Cycle time with wider trees: 112 → 237 ms (`work/w0/w0-F8c-b.md:15`).
- Forced K=8 sampled: τ 3.19 but 1773 MB/cycle, 6.94 tok/s (spec 76 S_K8, MEASURED).
- Spec 70 T10–T12 (tree mask, engine acceptance) were never run (`70-sixteen-at-10gb/tasks.md:18-21`).

### Numbers and labels used in this spec

- MEASURED: spec 76 table (τ, MB/cycle, tok/s per arm, one rep each); 196 MB/row fit (222 + 196·K).
- MEASURED (spec 70 T7, offline, DERIVED at W=2, ESTIMATE at W≥3): τ(k,W) table.
- DERIVED: Δτ = 0 for stop-on-non-chain; break-even +0.60 τ per row; −18% for one continuation row; ceiling 15.7
  (t1r §3).
- GUESS: none used for a decision.

## 2026-11-23 coordinator verdict: CLOSED — KILL at design (not built)
- Coordinator check of the drafter's argument: at the first rejected chain position, rejection sampling
  already emits one (distribution-exact) correction token. A non-chain candidate accept fills the same slot,
  so committed tokens/cycle are unchanged unless a continuation row is verified on the accepted alternative.
  With rows ≤ 4 a lane and flat bytes that row does not exist ⇒ Δτ = 0 (DERIVED). Adding it costs ~196
  MB/cycle (MEASURED, spec 76) for +0.071 τ ⇒ net slower. Agrees with spec 73 `work/w2/w2-I21-exac.md` KILL.
- Spec 85 T1r rank-1 estimate (+0.2–0.6) was based on spec 70 T7's continuation-counting τ; invalid at flat rows.
- Not pursued. Draft kept only as a record.
