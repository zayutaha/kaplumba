# Spec 79 — path to 95% drafter acceptance: feasibility + training design (2026-11-22)

## Goal
User goal (active): drafter acceptance ≥ 0.95 per position in sampled chat (T 0.7, top-p 0.8, top-k 20,
presence 1.5), exact outputs, no memory growth, drafter stays the same size (~0.52 GB). Produce a decision-grade
answer: either a concrete, buildable training (or architecture-at-same-size) plan whose predicted α ≥ 0.95 is
backed by evidence, or a proof-quality argument for the best reachable α and what blocks the rest.

## Facts to build on (verify, do not re-derive)
- α = Σ min(q, p) = 1 − TV(p, q) (spec 77 report §0).
- Spec 78 audit (`78-drafter-tv-audit/evidence/report.md`):
  - today's α1..4 = 0.713 / 0.643 / 0.697 / 0.776;
  - the support ceiling on today's 16 candidates = 0.960 / 0.913 / 0.934 / 0.938;
  - mode ceiling 0.90;
  - calibration +0.002.
  The gap is content.
- Earlier fine-tunes (READ these; spec 77 report §3.3 wrongly calls them mode-seeking):
  - `spec/splash-drafter-ft3/` used KL(T²)+CE soft distillation, LoRA r = 32, lr 3e-5, 12k steps, 47 min, on 200k
    decode tokens. Val τ went from 2.685 to 2.707 (+0.8%) and val loss oscillated.
  - `spec/splash-drafter-ft4/` used an acceptance-surrogate loss and got −0.1%. Its held-out surrogate loss ROSE
    (0.701 → 0.745), so a train/eval q mismatch bug is suspected and unverified.
  - `spec/splash-draft-finetune/` and `spec/splash-drafter-postmortem/`: T5 bug, T5b overfit at 20k tokens.
- The trainer modules (`~/.kaplumba/scratch/draft-ft/trainer`: DFlash2Model, LoRA, loss, candidate selector) and the
  200k dataset are DELETED (scratch was cleared). Surviving pieces:
  - `spec/splash-drafter-ft3/evidence/ft3_train.py`;
  - `spec/splash-drafter-data-200k/evidence/collect200k.py` (recollection ≈ 5 h of model time);
  - `spec/ideas-25tps/68-draft-proofreader/tools/`;
  - the 6275-record dump in `~/.kaplumba/data/draft-proofreader/`;
  - drafter weights in `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2{,.orig}`.
- Drafter design: 5 layers, reads target layers 5/15/25/35/45, a parallel block of 7 positions, 16 candidates per
  position, and a rank-256 edge selector. Engine source (read-only): `~/.kaplumba/dev/wt-59-t4i/runtime/model/`.

## Restrictions
Read-only research and offline CPU analysis only: no model load, no engine build, no engine edits, no commits.
The drafter's resident size must not grow.

## Requirements
- R1 Diagnose why ft3 (soft KL) moved α by only ~1%. Rank the candidate causes:
  - too little capacity in LoRA r = 32 versus a full fine-tune;
  - too low a learning rate or too few steps;
  - too little data;
  - a q mismatch, i.e. training the raw head while the engine's q comes from the 16-candidate selector plus the
    edge table (the edge table was not trained?);
  - the parallel-block architecture (no conditioning on earlier drafted tokens);
  - feature-tap mismatch.
  Cite path:line for each. Name the cheapest check per cause.
- R2 Find the best per-position acceptance published for same-size drafters on chat at T ≈ 0.7 (EAGLE-3, DFlash,
  HASS, Medusa, …), with sources. State plainly whether ≥ 0.95 has ever been reported, and on what workload.
- R3 Information bound. Estimate, from the 6275-record dump, how much of the target's next-token distribution is
  predictable from what the drafter can see (target features of the previous position + the anchor token). If
  possible, use an offline probe built only from files present: drafter safetensors weights, the dump. Report
  the best α1 such a probe reaches on held-out records, or why it cannot be built offline.
- R4 Recommend ONE plan:
  - data size and time on this Mac;
  - loss;
  - which weights are trained (including the selector/edge table);
  - where the eval measures the ENGINE's q;
  - the expected α per position with its evidence;
  - the kill gates.
  If 0.95 is unreachable, give the highest defensible α and the tok/s it buys (ledger:
  tok/s = τ·1000/((222+196·K)/4.25 + 25.3)).

## Acceptance
`evidence/report.md` with every number labelled MEASURED / DERIVED / GUESS, and the verdict on the first lines.
