# Exact prefill 800 review: budget

## Goal
Audit the 800 tok/s feasibility budget: distinguish live versus padded FLOPs, measured versus theoretical throughput, updated versus stale profiles, and additive versus overlapping savings. Derive numerical necessary conditions for 4788 tokens / 800 tok/s. Check underlying evidence files and identify unsupported claims.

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
4. Audit the 800 tok/s feasibility budget: distinguish live versus padded FLOPs, measured versus theoretical throughput, updated versus stale profiles, and additive versus overlapping savings. Derive numerical necessary conditions for 4788 tokens / 800 tok/s. Check underlying evidence files and identify unsupported claims.

## Acceptance criteria
Written review with evidence and numerical checks; coordinator resolves discrepancies between two independent Luna reviews. No new empirical verification claimed.

## Open questions
No scope questions. Feasibility and source/evidence uncertainties are the research output, not permission to weaken constraints.
