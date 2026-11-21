# 73 — Decode 2x, verified before built (12.2 → ≥24.4 tok/s at 10.7 GB, exact)

## Goal
Produce a **verified** plan that doubles sampled multi-turn decode speed of the shipped Splash chat
(`~/.kaplumba/bin/splash-chat`: Qwen3.8-Flash-Next IQ3_S + DFlash drafter, `--expert-memory 4950M`, shared pool,
2362 slots / 4738 MiB arena) from **12.19 tok/s to ≥24.4 tok/s at ≤10.7 GB**, with output exactly identical.
Then Sonnet subagents implement it stage by stage. "Verified" means every gain in the plan is derived from
measured numbers already on disk or from offline simulation on saved traces. The prediction model must reproduce
today's measured speed (±5%) and the speeds of past live A/Bs before anyone trusts its forecast. If no exact path
reaches 24.4, the plan states the best reachable exact speed and the **single** rule-bend that would reach 24.4,
with its cost.

## User decisions (2026-11-21)
- Target ≥24.4 tok/s, measured as usual: multi-turn chat, recommended sampling preset, never greedy as the metric.
- Exactly identical: greedy token-identical, sampling distribution-exact (proof plus statistical test), no change to
  quantisation or compression format.
- Memory: steady footprint ≤10.7 GB total. Memory MAY move between parts (shrink X, grow the expert cache).
  Wired memory, Cached Files and swap must not rise above today's.
- DFlash drafter: no retraining. It is already trained as well as it can be (specs splash-drafter-*).
- Multi-candidate verify (checking several of the drafter's ranked options per position) is ALLOWED.
- SSD layout change (co-locating co-used experts) is allowed ONLY if offline numbers on saved traces prove a gain.
- If blocked: best exact gain plus the one rule to bend, with its cost.
- Research helpers: opencode `opencode/hy4-flash-free`, unlimited quota. They read code and run offline math on
  saved data only. They never load the model, build, or edit engine code. The coordinator only plans and verifies.
  Implementation is done by Sonnet subagents.

## Non-goals / restrictions
- No quality loss of any kind: no expert skipping, no top-k change, no approximation, no KV/state quantisation
  beyond what ships today, no lossy compression.
- No drafter retraining or replacement by a trained model.
- No memory increase: no mlock, no file-backed Metal arena / newBufferWithBytesNoCopy on file pages, no growth of
  Cached Files as a hidden cache (user declined twice: spec 69 R7, spec 72 file-cache decision). No 15 GB config.
- No new or external hardware, ever (AGENTS §8). No cloud offload.
- Engine code stays C++/ObjC++/Metal. Python only for offline analysis and harnesses.
- One model process at a time, only via `spec/ideas-25tps/bench_common/gpujob.py`. Every live harness pins
  `--expert-memory 4950M` and calls `72-sixteen-live-tests/assert_config.sh`. This applies to the implementation
  phase only; the planning phase loads no model.
- No idea that is already on the dead list (FACTS.md §Dead) may be re-proposed unless it names the specific
  changed condition that invalidates the old kill, with numbers.

## Requirements
- **R1 Facts.** A verified fact sheet `FACTS.md` for the 12.19 tok/s config. It covers: the per-cycle time ledger,
  bytes/token, hit %, τ (committed tokens/cycle), GPU ms/cycle, SSD busy %, the memory ledger by component
  (fixed vs movable), the model and expert shapes, the verify mechanics, the available offline datasets, and the
  consolidated dead list. Every number cites `path:line`. Each fact is extracted by ≥3 independent helpers, and the
  coordinator resolves disagreements by reading the source.
- **R2 Calibrated speed model.** A per-cycle timing model `model/speed_model.py` that predicts tok/s from
  (τ, bytes/token, SSD rate, overlap, fixed GPU/host ms). It must reproduce, within ±5%: today's 12.19, the six
  spec-69 arena-sweep points, and the observed nulls of past live A/Bs (spec 72 D30: +5 pt hit with no tok/s gain;
  D23 lend +0.39). If it cannot explain a null, it is not calibrated.
- **R3 Ideas.** Idea generation by many hy4 helpers over disjoint lenses (LENSES.md). Each idea is one record:
  mechanism, exactness argument, memory delta, gain arithmetic using FACTS numbers only, and a dead-list check.
- **R4 Kill tests.** Every de-duplicated idea gets ≥3 independent adversarial kill agents. An idea survives only
  if no kill holds after the coordinator checks it against the source.
- **R5 Offline proof.** Every survivor gets an offline simulation or measurement on saved data (route traces,
  draft-proofreader dataset, cycle logs, read-only engine source) by sandboxed math helpers. Scripts live under
  `work/`, a sabotage run must be shown to break each script (AGENTS §3), and the coordinator re-runs the script.
- **R6 Stack forecast.** Proven survivors are combined in the speed model, including their interactions
  (for example, more verify rows change hit rate; a bigger arena changes the value of better replacement).
  Output: predicted tok/s with a low/high band.
- **R7 Go / no-go.** GO only if the LOW end of the band is ≥24.4 at ≤10.7 GB. Otherwise write the best exact plan
  plus the single rule-bend (named, costed) that reaches 24.4, and ask the user before implementing.
  **Iterate before asking (user directive 2026-11-21):** a NO-GO does not end the search. Run another round —
  new lenses derived from what the last round measured (P0/P1-style live facts, kill reasons, proof gaps), then
  W1→W2→W3→W4 again — until a GO, or until every exact path is exhausted with written kill evidence. Only then
  present the best exact plan and the rule-bend to the user.
- **R8 Staged implementation (after GO and user confirmation).** One sub-spec per stage, each implemented by a
  Sonnet subagent in its own worktree off `~/.kaplumba/dev/splash-exact`. Each stage is flag-gated and default off
  until accepted. After each stage: live ABAB ≥3 pairs at the guarded 10.7 GB config, an exactness suite, and a
  memory gate. **Pilot gate:** if a stage's live gain is <70% of its forecast, stop, re-calibrate R2, re-plan.

## Acceptance criteria
- **A1** `PLAN-2X.md`: every stage carries its forecast, evidence, exactness argument, memory delta and kill gate.
  The speed model's calibration table (R2) is reproduced by the coordinator from a clean run of the script.
- **A2** Live: sampled multi-turn tok/s median ≥24.4, ABAB vs today's splash-chat config, ≥3 pairs, gain > spread.
- **A3** Memory: steady `phys_footprint` ≤10.7 GB (±0.1); wired + footprint + Cached Files not above today's;
  zero swap growth.
- **A4** Exact: greedy token-identical on the ident suite. Sampled: acceptance-rule unit test against brute-force
  enumeration, plus a same-seed regression. Every coverage claim is sabotage-backed (AGENTS §3).

## Open questions
- None from the interview. Any rule-bend found under R7 goes back to the user before implementation.
