# Spec 85 — Keep the SSD busy with useful reads (decode tok/s)

## Goal

During multi-turn chat in `splash-chat`, Activity Monitor shows the internal SSD well below its
read ceiling, while decode is SSD-bound at the 10.7 GB memory budget (spec 84: 12.11 tok/s median,
`late` demand reads, ~8.3 GB of unused prefetch per chat). Find *why* the SSD is idle or busy with
useless reads during decode, then change the engine so that more of the SSD's time goes to expert
bytes the next verify step actually uses. Target metric: **tg/s (decode tok/s), multi-turn, sampled**.
A busier SSD is only a means; a change that raises SSD utilisation without raising tok/s is a failure.

**Umbrella goal (user, 2026-11-23):** 18 tok/s *consistently* in multi-turn sampled chat, no quality loss,
no memory increase. This spec is the first step; it is complete on its own acceptance criteria below, and
the remaining gap to 18 is carried into the next spec. T1's report must also state, from its measured
timeline, the tok/s ceiling if the SSD were perfectly used (DERIVED), so we know how much of the 12 → 18
gap the SSD can close.

## Non-goals / restrictions

- **Memory:** steady `phys_footprint` must stay ≤ 10.70 GB with the standing config
  (`--expert-memory 4950M`, 2362 slots, `assert_config.sh` PASS). No new resident buffers that push past it;
  swap growth 0.
- **Exactness:** greedy output bitwise-identical to the current deployed engine; sampled output
  distribution-exact (same seed → same tokens). No quantization change, no KV quantization.
- **No new hardware** of any kind (AGENTS.md §8).
- No regressions in TTFT (follow-up and paste5k) or prefill pp/s beyond run-to-run spread.
- Already measured and rejected — do not re-propose without a new root cause:
  `SPLASH_SSD_READERS=12` (11.63 vs 12.11), `SPLASH_EXPERT_PREFETCH_LIMIT=3` (10.60),
  `SPLASH_WEIGHT_NOCACHE=1` (9.34), `SPLASH_VERIFY_SAMPLED_MAX_ROWS=6` (10.91),
  `SPLASH_VERIFY_PRIOR=wide|fixed_high`, `SPLASH_VERIFY_EXPLORE_CYCLES=0`
  (spec 84 `implementation_notes.md`).
- New engine behaviour goes behind a `SPLASH_*` env flag, default off; flag-off output and speed unchanged.
- No Python in engine code.

## Requirements

- **R1 Diagnosis.** Measure, over a tg4 run at the standing config, a timeline of SSD activity during
  decode: bytes/s achieved vs. the device's measured sequential and random 1.4 MiB-read ceilings
  (measured on this box, not quoted), reader queue depth over time, idle gaps and where in the
  decode cycle they fall (per layer / between cycles / during verify), and split of read bytes into
  used-demand, used-prefetch, unused-prefetch, late. Output: a ranked list of causes with MB and ms.
- **R2 Fix.** Implement the change(s) that R1 ranks highest, behind env flag(s), in the engine.
- **R3 Speed.** Flag-on beats flag-off on tg4 multi-turn sampled decode by more than the observed
  spread, ABAB ≥ 5 pairs, medians and spread reported.
- **R4 Memory.** Flag-on steady footprint ≤ 10.70 GB, swap growth 0, `assert_config.sh` PASS.
- **R5 Exactness.** Flag-on greedy tokens bitwise-identical to flag-off on short / chat4 / mid / paste5k
  (`75-integrate-p10-p29/test_integration.py` scenarios); a sabotage run proves the check can fail.
- **R6 No side regressions.** TTFT (followup, paste5k) flag-on vs flag-off within spread.
- **R7 Ship.** If R3–R6 pass, install the new binary as `~/.kaplumba/bin/stack/splash` (old kept as
  `splash.bak-pre85`) and turn the flag on in `~/.kaplumba/bin/splash-chat` — only after the user is told.

## Acceptance criteria

- `implementation_notes.md` holds the R1 cause ranking with MEASURED numbers.
- ABAB ≥ 5 tg4 table (flag off vs on): median tok/s, spread, footprint, swap, late, unused MB.
- Identity check PASS on all scenarios + recorded sabotage failure message.
- If no change beats spread, the spec closes as a recorded negative result (with the cause ranking) and
  nothing ships.

## Open questions

- None from the interview (2026-11-23). User answers: symptom seen in Activity Monitor; goal = tok/s;
  memory stays ≤ 10.7 GB; engine changes allowed; exact output required; worker = agy.
