# 72 plan

## Engine + harness facts (read-only recon 2026-11-20)
- C++ splash engine: `~/.kaplumba/dev/splash-exact` (= wt-stack → wt-59-t4i, HEAD dfcca31); worktrees off it.
- GPU runner: `spec/ideas-25tps/bench_common/gpujob.py <who> --timeout SEC -- <command>`. Single runner serializes
  all model loads; rejects direct serve-native; refuses to nest inside a runner job. Runner logs memory-pressure
  kills. `scripts/gpuq status` is diagnostics only — never a load gate (AGENTS §10.1).
- Baseline before batch: no model process (stale lock pid gone), queue 0, `top` 2.6 GiB unused (misleading),
  swap 3156 MiB. Memory stop-rule: swap +2 GB or "KILLED (memory pressure critical)" → halt everything.
- Harnesses live in each spec: `bench/run.py` (ABAB scenario runs), `bench/ident.py` (greedy identity),
  `bench/carry.py` (multi-turn), `bench/ssdbench.py` (offline, no model), `run69.py` (memory/swap gates).

## Execution model
One native `general` subagent per test, launched FOREGROUND one at a time in the R1 order (so P10 completes
before P12, etc.). Each agent builds in its own worktree, runs its settling command(s) through gpujob.py, and
returns a report. Coordinator checks memory between tests and enforces the stop-rule. No two agents touch the
same file (disjoint worktrees). Model-loading is serialized by gpujob.py + engine flock.

## Per-test build + settle (from SIXTY_LOG.md NEEDS-LIVE sections)
- **P10** prefill-on-arrival: client 2048-aligned cut refinement; harness `65/.../evidence/ta1/`; ABAB≥5 typeahead
  on/off, compare answer md5 + post-Enter TTFT; watch flag tax +86–156 ms and peak RSS.
- **P12** background-prefill-on-attach: wire attach→background score job + cache_salt; live cached_tokens + Enter
  TTFT A/B vs control. Primitives exist (frontend.py:598-639).
- **P29** fixed split-K: implement fixed K partition + split order (LinearGguf.cpp:345-349,577-586); bitwise-across-M
  gate (M=1..1664, SPLASH_SPLIT_INVARIANT=1) + speed ABAB; +8.5 MB partials. Waiver already approved (spec 59).
- **D23** I1: no engine change; env `SPLASH_EXPERT_DECODE_BYTES=5750M`; run69.py tg4 ABAB≥3; footprint/swap proof.
- **D19** SSD ceiling: offline ssdbench.py 8/16 + C sweeper, no model (safe, quick). KILL if rand2m median <6.875 GB/s.
- **D05** unused lanes: rebuild `SPLASH_MAXIMUM_BATCH_WIDTH 2u`; A/B slots/tok/s vs 4-lane baseline.
- **D30** PLE off path: implement draft-time hash + prefetch into row cache; ABAB tok/s + stage_ms; invalidation gate.
- **D06** right-size+lend: right-sized build + `SPLASH_EXPERT_DECODE_BYTES=253000000`; footprint must be ≤10.70 GB.
- **D20** bundle: gen-stamp + R-row + GDN-phase-B (label item 3 GUESS); ABAB×2 + ident.py.
- **D07** victim cache: mincore() census of arena∩page-cache overlap; KILL if <300 MB (read-only w.r.t. engine logic).
- **D11** resident proofreader: implement 8-row probe; time over ≥300 tokens; KILL if >25 ms.
- **P01** layer-47 KV-only: KV-only flag + spec-52 ident harness; identical md5 + sabotage changes chat4.
- **D04** high-water: add per-allocation high-water instrumentation; 3-turn chat; KILL if slack <150 MB.
- **P06** 256-token checkpoints: checkpoint-interval mode; edit/regenerate TTFT A/B; peak footprint gate.
- **D12** layer-skip self-draft: skip-layers probe; acceptance τ + draft time; KILL if gain <1.3× or doesn't fit idle.
- **P14** thermal: needs interactive sudo powermetrics (`sudo -n` refused) — expect blocker; fall back to pmset -g therm.

## Risks / fallbacks
- Memory crisis recurrence → stop-rule; only one model process ever; queue is the serialization point.
- 16 sequential foreground agents is long; coordinator may pause between for memory checks.
- Some probes need design decisions (P29 split-S value, D30 invalidation) — agent picks minimal correct value, documents it.
- P14 likely blocked by sudo → record blocker, do not burn a model slot.

## Requirement → task map
R1/R2→agent prompts (T01–T16); R3→report format; R4→coordinator memory checks; R5→notes. A1–A3→final notes.
