# T1 — Runtime and architecture audit

The parent scope is `spec/inkling-performance/`. Read the current Kaplumba engine, server and UI, the downloaded Inkling target/drafter metadata, the installed Splash runtime, the current Inkling llama.cpp build, and primary upstream references. Recommend a practical, repository-compatible design that can meet the user's decode, prefill, exact-quality, memory, MoE-offload, and Studio UI requirements.

## Restrictions

- This is a read-only audit. Do not load a model, run model benchmarks, or edit application source.
- Do not modify reference checkouts, the user's dirty worktree, model files, or installed runtimes.
- Do not copy code. Report license facts for every candidate source. No AGPL-derived code is proposed for porting.
- Own only `spec/inkling-performance/research/t1-audit.md` and this agent's handover notes.
- Do not stage or commit.

## Requirements

1. Determine whether the Rust engine can load the target/drafter architecture and GGUF layout without approximation; cite source paths and lines.
2. Compare existing local Splash and llama.cpp Inkling capabilities, exact expert offload, context memory, sampled decoding, prefill, and Studio routing. Cite primary source paths/lines and record any reported benchmark as a report, not local evidence.
3. Inspect oMLX as an implementation reference only. Explain which mechanisms preserve exact KV and which would violate the project restrictions.
4. Recommend a minimum-scope integration that keeps the project single-user, obeys the no-Python product rule, uses the existing web UI, and serializes model loads.
5. List up to five separate, falsifiable implementation experiments ordered by likely value; for each, name files, correctness gate, speed/memory metric, and likely failure mode.

## Acceptance

The audit answers all five requirements with citations and distinguishes verified local facts from upstream claims and hypotheses. No model process was started and no application source was edited.
