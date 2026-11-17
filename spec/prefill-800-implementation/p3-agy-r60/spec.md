# P3: agy r60 ideas (cold prefill)

Source: agy plan (copied as agy-plan.md, from ~/.kaplumba/scratch/research/agy/r60/plan.md, 2026-11-17), reviewed by
the coordinator. Parent spec rules apply (exact output, gpujob only, Amendment 2: total peak memory ≤ +500 MB).

## Review verdict
- 800 tok/s (5.87 s at 4,699 tokens) is not reachable under the rules: agy's floor 7.03 s (DERIVED) agrees with
  spec 58's 7-9 s floor analysis. Realistic target for this package: ~10.2-10.5 s from 12.1 s.
- Accepted for implementation: R2 (T21b2 extension of the CPU+GPU column split; identity + sabotage evidence exists in
  spec 58 evidence/t21b2/, ABAB never ran), R4 (pre-size prefill scratch to remove the 240-285 ms `[lend] pools resized`
  host stall, MEASURED in evidence/t21b/ident/r1/server.log:17,21,84), R5 (layer-47 Q rows only for the last token;
  agy exactness probe PASS). Check R5 against T7 (37b4ead, which already does last-row work on layer 47) first.
- Needs a microbenchmark before any implementation: R1 (MoE expert tiles partly on CPU, -0.71 s DERIVED, no MoE-shaped
  test yet). Deferred until P2 (merged MoE tiles) lands, since both touch MoE.
- Deferred (small, adds a second queue): R3 (-0.085 s).

## Requirements
- P3.1 Base: merge accepted T21b (wt-58-cpu 8619e52) onto deaa890, then apply the T21b2 stash (wt-58-cpu stash@{0});
  default-on only after gates. Gates: identity x3 (short/chat4/mid/paste5k/paste8k + followup) = reference md5s,
  sabotage per projection, ABAB x5 paste5k/paste8k vs deaa890, footprint delta reported.
- P3.2 Remove the lend/pool-resize stall on cold prefill by pre-sizing (or pre-reserving at load) the prefill arena,
  memory delta ≤ +300 MB, measured by OS phys_footprint. Same gates. Must not slow decode or follow-up.
- P3.3 Layer-47 query rows: only if T7 does not already cover it; same gates.
- P3.4 (later) R1 microbenchmark on real MoE shapes; go/no-go.
