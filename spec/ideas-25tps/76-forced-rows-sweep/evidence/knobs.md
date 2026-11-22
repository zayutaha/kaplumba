# Spec 76 T1: knobs that force the verify rows K (read from source, no engine change)

Source read: `~/.kaplumba/dev/wt-59-t4i/runtime/` (the same tree as `~/.kaplumba/bin/stack/splash`; `strings` on the
binary shows `SPLASH_DECODE_TRACE`, `SPLASH_VERIFY_ROWS` and `--verify-rows auto|all|fixed1|fixed2|fixed3`).

## The forcing knob

| Want | How | Where |
|---|---|---|
| K = 1, 2, 3, sampled AND greedy | `--verify-rows fixed1|fixed2|fixed3` (run69 arm key `VERIFY_ROWS=fixed2`, passed to `server.server` as `--verify-rows`), or env `SPLASH_VERIFY_ROWS=fixed2` | `engine/NativeArguments.cpp:80-86` (parse), `:123-124` (env), `:199` (CLI); `model/Runtime.cpp:2741-2752` (`fixedRows` caps `selectorMaximumRows`) |
| K = 8 (every row), sampled AND greedy | `--verify-rows all` (`VERIFY_ROWS=all`) | `model/Runtime.cpp:2741-2746` (`All` = no cap, every row); `model/Runtime.cpp:4701-4705` (`budgetsVerifyRows` is true ONLY for `Auto`, so `All`/`Fixed*` skip the adaptive budget entirely and verify `min(retention, cap)` rows with `everyRow`) |
| K = 8 sampled, without `all` | `SPLASH_VERIFY_ADAPTIVE_SAMPLED=0` under `auto` (sampled batches then take the `everyRow` model) | `model/VerifyBudget.cpp:97-98`; `model/Runtime.cpp:2716-2729` (`shouldUseAdaptiveRows` is false for sampled batches unless `adaptiveSampled`) |
| Adaptive reference (shipped) | `auto` + `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` (already in the launcher env) | `~/.kaplumba/bin/splash-chat:37`; `model/VerifyBudget.hpp:36-46` |

Caveat for greedy: under `auto`, a GREEDY batch is always adaptive (`shouldUseAdaptiveRows` returns true when
`!sampledBatch`, `Runtime.cpp:2716-2729`), so `SPLASH_VERIFY_ADAPTIVE_SAMPLED=0` does NOT force greedy. Only
`fixedN` or `all` do.

## Values that CANNOT be forced

- Sampled K = 4, 5, 6, 7: no exact knob.
  - `SPLASH_VERIFY_SAMPLED_MAX_ROWS=N` (`model/VerifyBudget.cpp:101`, applied at `model/Runtime.cpp:2755-2758`)
    is only a CAP. It applies only when `adaptiveSampled` is on and the config is `Auto`, and the adaptive model
    still chooses rows up to the cap. Not a force.
  - `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1` (`VerifyBudget.cpp:99-100`, `Runtime.cpp:2722-2737`) is a per-lane stopping
    rule driven by confidences. Not a force.
  - `SPLASH_VERIFY_PRIOR={dflash,wide,fixed_high}` (`VerifyBudget.cpp:85-96`) only changes the prior of the
    adaptive model; the fit still decides. Not a force. (`fixed_high` is a name, not a forcing mode.)
- Greedy K = 4..7: no knob (`fixedN` tops out at 3, `all` is 8).
- Sampled K = 8 via `all` and via `auto + ADAPTIVE_SAMPLED=0` take the same `everyRow` path.

## How K is verified (per run)

- `SPLASH_DECODE_TRACE=<file>` (`model/DecodeTrace.hpp:93`, written at `model/Runtime.cpp:3166-3210`, unconditional,
  not behind `SPLASH_RUNTIME_INSTRUMENTATION`). Each cycle record has `verified` (= K actually used, `Runtime.cpp:3182`),
  `maximum_retained`, `retained`, `accepted`, and `temperature_bits` (sampled iff temperature > 0).
  Size limit: `SPLASH_DECODE_TRACE_LIMIT_BYTES` (`DecodeTrace.hpp:204-207`).
- Log: `Done · ... N tok/cycle` lines in `server.log` (run69 `done_lines`), which is `output / cycles`.
- Slot trace (`SPLASH_EXPERT_SLOT_TRACE`) gives the SSD bytes for B_phys (R3).

## Other knobs checked

- Draft filter: `SPLASH_DRAFT_MATCH_SAMPLER=1` (`ops/DraftSelector.cpp:26-32`) makes the draft sample with the
  request's top_k/top_p/min_p. It is ON in the launcher (`splash-chat:37`). Setting it to `0` is the only relaxation
  found. No draft-temperature knob exists. `SPLASH_DRAFT_MATCH_PENALTIES` (`DraftSelector.cpp:34-48`) is a
  penalty knob, not a filter relaxation.
- Exploration cycles: `SPLASH_VERIFY_EXPLORE_CYCLES` (`VerifyBudget.cpp:106-112`) forces ALL rows on every 32nd
  adaptive cycle (not relevant to forced arms, which have no adaptive budget).
