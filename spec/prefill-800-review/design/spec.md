# Exact prefill 800 review: design

## Goal
Audit remaining exact optimization designs against current engine source and rejected attempts. Prioritize same-step CPU splits, merged expert tiling, scratch reuse, and removal of redundant work. Seek a defensible way toward 800 without treating a failed implementation as a mathematical impossibility. For each candidate give touchpoints, hazards, memory lifetime, estimated upper bound, cheapest falsification experiment, and stop condition.

## Confirmed scope
User confirmed on 2026-11-17: fresh ~4788-token paste, 800 tok/s, identical answers, no extra peak memory, unchanged follow-ups, same Mac; documentation-only specs and commits authorized.

## Non-goals / restrictions
- No product code edits, builds, model loads, new benchmarks, or deployment. Read existing evidence only.
- No new or external hardware, ever; same M4 Pro 20 GPU cores, 24 GiB RAM. No quality loss or additional quantization.
- Do not alter unrelated work. No claims of newly demonstrated test coverage.
- Existing spec 58 concerns the Splash Qwen/MoE runtime; do not silently substitute the standing Gemma/Rust engine target.

## Requirements
1. Read spec 58 HANDOVER.md, spec.md, tasks.md, implementation_notes.md and relevant evidence/source.
2. Cite exact local paths and lines; separate measured facts, calculations, guesses and open experimental questions.
3. Give a plan with exactness, footprint, timing and follow-up gates; do not promise unsupported 800 tok/s.
4. Audit remaining exact optimization designs against current engine source and rejected attempts. Prioritize same-step CPU splits, merged expert tiling, scratch reuse, and removal of redundant work. Seek a defensible way toward 800 without treating a failed implementation as a mathematical impossibility. For each candidate give touchpoints, hazards, memory lifetime, estimated upper bound, cheapest falsification experiment, and stop condition.

## Acceptance criteria
Written review with evidence and numerical checks; coordinator resolves discrepancies between two independent Luna reviews. No new empirical verification claimed.

## Open questions
No scope questions. Feasibility and source/evidence uncertainties are the research output, not permission to weaken constraints.


## Scope amendment (2026-11-17)
The user authorized preparation of implementation specs based on the coordinator's reviewed PLAN.md. This review folder remains a documentation-only evidence review; its completion now includes correcting the acceptance status and source citations identified during reconciliation. Product implementation, builds, model loads, fresh benchmarks, and deployment are out of scope for this review agent. The implementation work is separately specified under `spec/prefill-800-implementation/` and must follow its ordered gates.
