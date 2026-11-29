# h1-traces: what the existing traces say (research only, no model run, no build)

Data: spec/splash-iq3-sustained-42-47tps/evidence/oracle-ceiling/trace3-routes.jsonl.gz
(22,560 decode route records = 470 cycles x 48 blocks, plus 18,096 prefill records; trace3 = 13.3 tok/s arm,
hit 0.769, 2.2 tok/cycle). Timing: splash-iq3-expert-prefetch-50tps/evidence/native-cycle-screen-20261101/decode-cycle-trace.jsonl.
Binary used by the oracle run: ~/.kaplumba/dev/wt-packed (not wt-chat); code reads below use ~/.kaplumba/dev/wt-chat (HEAD 943a1eb).

## Measured from the traces (offline, jq)
- Record shape: 8 rows x (10 routed + 1 shared, sentinel 512) = 88 selected entries; verify_rows is [3] in
  every decode record of trace3 (rows 3..7 unverified).
- Expert union per block-cycle over ALL 8 rows: 45.5 (min 15, max 80). Over VERIFIED rows only (0..2): 21.8.
  Per-block means range 32 (block 15, 31, 39) to 67 (block 0), all-row basis.
- Row novelty over verified rows: row0 = 10 experts; row1 adds 6.17 new; row2 adds 5.64 new. So adjacent draft
  rows share ~38% of their routes (random top-10 of 512 would share ~2%): routing is strongly correlated.
- Cross-cycle reuse: 44.7% of a block's verified-row union was in the same block's union one cycle earlier
  (all-row basis: 58.8%). Random baseline ~4%.
- Cycle time vs expert count: 467 cycles, mean 165 ms (min 85, max 342). Pearson(cycle duration, verified-row
  union per cycle) = 0.30. Union size explains ~9% of cycle-time variance; the rest is not "more experts".
  (Union is not miss count: no cache state in this trace.)
- Acceptance (native-cycle-screen, 56 cycles, 7 proposals): 0 accepted 21x, 1 15x, 2 8x, 3 2x, 4 3x, 7 5x.
  Bimodal; cycles with full accept are not cheaper in wall time (verify shape is fixed at 8 rows).

## Code facts that change the picture (read, not assumed)
- ~/.kaplumba/dev/wt-chat/runtime/metal/abi/ExecutionGeometry.h:5-7: 8 draft query rows, 7 proposals, 8 verify rows.
  The brief's "R=4" is stale; the 21-drafter-sampler-alignment report's tau(R=4) table is a 3-proposal config.
- runtime/metal/kernels/shared/moe.metal:167-172 and :187-200: a verified grouping skips routes whose row is past
  the lane's verify rows. So unverified rows read no experts. The engine already does what h1 would propose.
- runtime/model/VerifyBudget.cpp:172-175: adaptive rows only when `!targetOnlyGreedy && !sampledBatch && !exploring`.
  Runtime.cpp:2291-2299 sets everyRow=true (verify every row) otherwise. DraftSelector.hpp:49 defaults everyRow=true.
- DEVELOPMENT.md (~lines 1944-1996): auto budget picks rows for MoE targets; "every 32nd cycle of a lane count
  verifies every row"; says sampled outputs keep their distribution. The code gate above says the opposite for
  sampled batches. ONE OF THEM IS STALE. This must be checked before any sampled-path claim (see Finding A).
- DEVELOPMENT.md:1948 quotes ~43 experts a layer for all 8 rows vs 17 for 2 rows; our trace gives 45.5 vs 21.8
  for the same comparison (consistent).

## Ideas (ranked)

### I1 (best): demand-priority expert reads (ideas-25tps README #10, still open)
- Mechanism: the shared SSD reader queue is FIFO; must-have (demand) expert reads wait behind speculative reads.
- Evidence: splash-ssd-stall-rootcause/implementation_notes.md:14-15: demand latency 1.93 ms, 43% queueing;
  speculative tasks 225k, queue 1.45 ms. :24: head-of-line test (SPLASH_EXPERT_READ_AHEAD=off) "NOT RUN".
  Trace support: the cycle-time spread is not explained by expert count (r=0.30, above).
- Arithmetic: cycle = 100 ms, SSD wait 50 ms. If 10-20% of that wait is queueing behind speculative reads that
  demand reads could bypass: 5-10 ms saved -> 100/95..100/90 -> +5% to +11% tg/s (17.7 -> 18.6..19.7). Speculative.
- Why not dead: not on the dead list. Speculation is not turned off: report.md:19 shows "speculative off" at
  13.39 tok/s, so the lever is ordering, not removing speculation.
- Fails if: disk is bandwidth-bound (3.6 GB/s with speculation on vs 2.3 off, report.md:35). Reordering cannot
  create bandwidth; it only moves waits.
- Bit-exact: yes (reads are the same bytes; only order changes). Memory: unchanged.
- Cheapest test: per-read queue/service trace (SPLASH_SSD_TRACE, T2 NOT BUILT per splash-ssd-stall-rootcause/tasks.md:3),
  then ABAB A/B of demand-first vs FIFO at 1024 sampled tokens. Needs a build: not for now.

### I2: trim the every-32nd-cycle full verify (small)
- Mechanism: exploration cycles verify all 8 rows (DEVELOPMENT.md ~1966). They read 45.5 expert-slots/block vs
  21.8 for the budget's choice (2.09x), to keep the cost fit spread.
- Arithmetic: if one exploration cycle costs one extra SSD wait (<=50 ms), amortised over 32 cycles = <=1.6 ms/cycle
  = <=+1.6% tg/s, before the tau it buys back. Ceiling is below the run-to-run spread (3.7-6.4 tok/s noted in
  the project rules).
- Why not dead: not listed. Likely not worth an engine change.
- Cheapest test: count exploration cycles in /status and the trace; no build needed for the arithmetic.

### I3: price verify rows by predicted NEW experts, not the wall-time slope (speculative)
- Mechanism: the budget prices a row by a linear fit of wall time vs rows (DEVELOPMENT.md ~1975-1985). Row cost is
  really its new misses: row1 +6.2 new, row2 +5.6 new, and 45% of a union recurs from the previous cycle.
- Blocker: a row's experts are only known after the verify runs; the cheap proxy (previous cycle's union) is
  the same predictor family as the dead Markov/token-table ideas (79% recall; 0 tg/s). So this is only worth
  an offline test.
- Cheapest offline test: replay trace3-routes with predicted new-expert count = |row routes not in previous
  cycle's union| and compare with the actual; if precision < 80%, drop.
- Estimate: not computed; bounded by the budget's own tradeoff. I would not rank it above I1.

## Considered and rejected from the traces
- Pin the recurring 45% (hot pins: dead, lose 7.5 pt; cache-policy sims: LFU/hot-pin no better than LRU).
- Skip the "unverified" rows' reads: already done (moe.metal:167-200).
- Shorter fixed block: the auto budget already does it; fixed shorter block loses tau (DEVELOPMENT.md ~1990).

## Findings to resolve before any sampled-path work (Finding A)
- Code (VerifyBudget.cpp:172-175) says sampled batches verify ALL rows; DEVELOPMENT.md says the budget applies to
  sampled outputs. The metric we report is sampled tg/s. If the code is right, sampled cycles read ~2x experts
  on the rows the budget would skip. Check: which path trace3 (verify=3) took, and Runtime.cpp's sampledBatch
  definition. This is a 1-hour read, no model run.
- Finding B: DEVELOPMENT.md:119 says `--verify-rows auto` makes greedy/seeded outputs vary run to run. That
  conflicts with the bit-exact restriction in spec.md; the restriction needs a stated exception.
- Finding C: trace3 is an oracle replay (SPLASH_EXPERT_ORACLE_ROUTES, oracle3_run.sh:8); its verify=3 comes from
  that setup, not from production auto.
