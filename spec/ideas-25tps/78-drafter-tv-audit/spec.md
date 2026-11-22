# Spec 78 — offline acceptance-ceiling audit for the drafter (2026-11-22)

## Goal
User goal: drafter acceptance ≥ 95% per position in sampled chat (spec 77, R6). Spec 77's report
(`77…/evidence/report.md` §3.3 stage 1) says to run a free offline audit first. Sampled acceptance of a proposal
q against the target p is α = Σ_x min(q(x), p(x)) = 1 − TV(p, q). This audit measures, on existing data with
NO model load, how far today's q is from p, and which ceilings stand between today and 0.95.

## Data (read-only)
- `~/.kaplumba/data/draft-proofreader/index.json`, `chunk-00000.bin` (6275 decode records: 5-layer target features
  plus the verifier's post-filter top-32 p per committed token) and `draft_reference.bin` (3154 draft cycles ×
  7 positions × 16 candidates). Read the schema in index.json.
- A reader for the same format: `spec/ideas-25tps/21-drafter-sampler-alignment/tools/analyze.py`. Also see
  `spec/ideas-25tps/68-draft-proofreader/tools/` for how draft_reference is parsed. The ft4 held-out dump that
  spec 21 used no longer exists.

## Restrictions
- Offline only: no model load, no engine build, no engine source edits. CPU Python; RAM < 2 GB; stream the files.
- Output exactness is not affected (analysis only).

## Requirements
- R1 Join draft cycles to the committed tokens and target p. For each position j = 1..7, use only cycles in which
  positions < j were accepted, so that p at j is the target distribution after the drafted prefix. Document the
  join and how many cycles are valid per position.
- R2 Today's α_j = Σ min(q_j, p_j) per position, with bootstrap SE. Cross-check against the live numbers
  (α1 ≈ 0.76, survival 0.76 / 0.50 / 0.32, spec 76 `evidence/report.md`). Explain any gap.
- R3 Ceilings per position, each as α_j:
  - (a) support ceiling: q = p renormalised over the drafter's 16 candidates;
  - (b) mode ceiling: one-hot on argmax p;
  - (c) calibration: the best per-position transform of today's q (temperature/power and a mixing weight),
    fitted on half of the cycles and evaluated on the other half;
  - (d) α_j split by whether earlier drafted tokens equal argmax of the drafter's own q (conditioning loss).
- R4 Sabotage: shuffle p across cycles. α must collapse; report it.
- R5 Verdict:
  - Is 0.95 reachable within the 16-candidate support? (If ceiling (a) < 0.95 at position 1, it is not reachable
    without changing the candidate count.)
  - How much of the gap is calibration (free, inference-only) versus content (needs training)?
  - Give tok/s via the ledger tok/s = τ·1000/((222+196·K)/4.25 + 25.3) for each ceiling at the best K.

## Acceptance
- `evidence/report.md`, leading with the verdict;
- scripts in `bench/`;
- every number labelled MEASURED / DERIVED / GUESS.
The coordinator re-runs one number.
