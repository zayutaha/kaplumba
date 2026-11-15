# 32 agy-r42-verify — check the two agy r42 ideas that survived coordinator critique
Source: ~/.kaplumba/scratch/research/agy/r42/full.md (ideas #8 and #1). Coordinator already killed #5 (own sweep: 0.7 MB QD>=4
is 4.5 GB/s vs 4.8 at 8 MB, so layout can gain <=7% disk rate), #7 (no provable mid-stack logit bound exists), and parked
#2/#6 (owned by spec/splash-gpu-step-diet), #3/#4 (existing specs 15/18).
## Goal
Measure, not estimate: (V1) is a fixed 3-row verify faster than prod auto? (V2) how much demand-byte saving can a
residency-biased drafter give at what acceptance cost?
## Restrictions
Exactness unchanged (V1 is a settings change; V2 is offline only). No engine code edits. One model process at a time.
## Requirements
V1 Prod config (stack_ab BASE_ENV, splash-chat launcher flags) vs --verify-rows fixed3 (binary accepts fixed1/2/3,
   NativeArguments.cpp:84-86; server rejects it — patch the harness copy outside the repo or run the binary directly, see
   30-verify-rows-sweep notes). ABAB >=3 pairs, 1024 sampled tok, seed 42: tg/s, engine tau (CYC lines), ms/cycle, demand MB/cycle.
   Also check agy's claim "extra row costs ~2.5 ms" against the measured per-row cost.
V2 Offline, existing traces only: for drafted tokens, fraction whose next-layer experts are resident vs not; estimate demand
   MB saved if the drafter prefers resident-expert candidates among near-ties, and the acceptance (tau) loss. Cite sources.
   If no trace has the needed fields, say so and stop.
## Acceptance
V1: report medians+ranges; "go" only if fixed3 >= +5% non-overlapping. V2: numbers + go/kill with reasoning. Kill is a valid outcome.
