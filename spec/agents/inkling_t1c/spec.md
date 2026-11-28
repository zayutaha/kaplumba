# T1-C — Audit the reported Inkling DFlash2 fork fix

The parent scope is `spec/inkling-performance/`. A LocalLLaMA report links `renoirvieir4/llama.cpp@0280b55a24727af3d2bb53dddb6faf1da358b44e` and claims a substantial DFlash2 speedup on Inkling 2 Mini. Audit this exact source change and its merge status before choosing the baseline build.

## Restrictions

- Read-only research. Do not edit application/runtime source, reference checkouts, the user's installed llama.cpp tree, or model files.
- Do not load or benchmark any model.
- Do not copy or propose copying code until you confirm the repository license and any parent commit/license implications.
- Own only `spec/inkling-performance/research/t1c-fork.md` and this agent's handover files.
- Report Reddit measurements as unverified claims; report only source facts as verified.
- Do not stage or commit.

## Requirements

1. Inspect the exact fork commit and compare it with official llama.cpp v1.1.0 and upstream PR #33073. Identify files, changed behavior, tests, merge status, and whether the relevant fix is already included in official master/release.
2. Explain the relevant Inkling loop/DFlash2 issue in plain code terms, including target-state capture, token embedding, vocab sizing, or sampler/correction behavior changed by the commit.
3. Check the source license and whether the commit is present in or derived from an upstream PR. State any attribution/porting requirements.
4. Assess whether this fix could plausibly close the local 60 tok/s gap and list the exact local A/B experiment needed. Do not use Reddit throughput as a forecast for the M4 Pro.
5. Recommend one candidate source revision for the coordinator's clean separate checkout. Cite exact source paths/lines or direct commit/PR links.

## Acceptance

The audit names the exact commit and affected files, distinguishes source facts from benchmark claims, confirms licensing/merge status, and recommends a testable local comparison. No model process or source edit was made.
