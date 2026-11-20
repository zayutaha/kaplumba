# 71 plan

## Architecture
Coordinator creates this spec, then launches 60 native `explore` subagents in parallel (one message,
one per idea). Each agent gets a self-contained prompt with its idea text + kill test from SIXTY.md,
the hard read-only rules, the engine source paths, and a fixed report format. Agents return findings
as their final response; they write no files. The coordinator collects all 60 responses and writes
`ideas/SIXTY_LOG.md` (verbatim) and `ideas/SIXTY_SHORTLIST.md` (ranked) under spec 70's ideas folder.

## Source layout agents may read
- Engine (C++/ObjC++/Metal) targeted by spec 70: `~/.kaplumba/dev/splash-exact` (= `wt-stack`).
  Key dirs: `runtime/model/` (ExpertStore.cpp, Runtime.cpp, VerifyBudget.*, DFlashDraft.cpp,
  SsdReaders.cpp), `runtime/metal/` kernels, `runtime/metal/backend/MetalBackend.mm`.
- Rust engine (secondary): `~/coding/kaplumba/crates/`.
- Offline data: `~/.kaplumba/data/draft-proofreader/`, spec evidence folders under `spec/ideas-25tps/*/evidence/`.
- Idea source + prior negatives: `.../70-sixteen-at-10gb/ideas/{SIXTY,LOG,PREFILL_LOG,EXTREME_LOG,SHORTLIST}.md`.

## Report format (every agent)
```
IDEA <D##|P##>: <one-line restatement>
TAG: EXACT | WAIVER:<rule>
VERDICT: KILL | SURVIVES-NEEDS-LIVE | WAIVER-REQUIRED
EVIDENCE: <path:line citations; file/data facts>
KILL TEST: <what was checked offline, result; or "NEEDS-LIVE: <exact command>">
PAYOFF/COST: <MEASURED|DERIVED|GUESS + short rationale>
```

## Sequencing
1. T0 spec folder + commit (this step).
2. T01–T60 launch all 60 agents in parallel (no file ownership conflicts — read-only).
3. T61 write SIXTY_LOG.md from collected responses.
4. T62 write ranked SIXTY_SHORTLIST.md + final notes.

## Risks / fallbacks
- 60 concurrent agents is heavy but read-only/CPU-cheap; no GPU/model, so no memory risk.
- Agents may cite stale line numbers; require `path:line` and a quoted snippet to count as evidence.
- If an agent cannot find the referenced code, it reports KILL? No — it reports SURVIVES-NEEDS-LIVE
  with the uncertainty stated, so uncertainty is not silently resolved into a KILL.

## Requirement → task map
R1→T01–T60; R2/R3→agent prompts (T01–T60); R4→T61; R5→T62; R6→all (read-only rules).
