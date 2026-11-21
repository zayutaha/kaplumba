# w1-L38-arch — Lens L38 (engine archaeology 1), stance: archaeologist

Read-only assignment. No model, no build, no file edited except this report. Sources read:
`WORKER-RULES.md`, `LENSES.md`, `FACTS.md`, dead lists (`ideas-25tps/README.md:28-30`,
`70…/SIXTY_SHORTLIST.md:112-136`, `72-sixteen-live-tests/tasks.md:5-40`), shipped launcher
`~/.kaplumba/bin/splash-chat:24-48`, engine source `~/.kaplumba/dev/wt-59-t4i` (HEAD dfcca31),
on-disk saved oracle runs `69…/t3/oracle/{greedy49_1,trace49_1,oracle49_1}/result.json` +
`oracle49_1/server.log` + `footprint-idle.txt`, and the sibling L38 lenses + owner lenses for
de-dup. Numbers tagged MEASURED (on-disk/source line), DERIVED (arithmetic), GUESS.

## Bottom line

**Zero deployable speed switches.** Every `SPLASH_*` flag that can move a frame term
(`G`, `R`, `f`, `B`; `FACTS.md:131-133`) is either already ON in `splash-chat:25-45`, killed by
name (`FACTS.md:111-122`), or owned by another lens (L01/L10/L14/L17/L20/L25/L26/L32/L39/L40).
The archaeologist's honest contribution is (a) a disposition census below and (b) **one
no-cost diagnostic gate** on the R6 "Belady" line: the only in-engine firing of the built
oracle hook at the target 4950M arena is MEASURED invalid and *slower*, so the +6.8–7.5 tok/s
Belady bound must not be booked until a deterministic replay passes a mismatch gate.
Frame bounds independently cap all archaeology at ≪2× (`FACTS.md:138-142`: every lever
stacked → 23.1 tok/s; `w1-L38-phys.md:10-17`: realisable ≤+0.5 tok/s).

## The dig — off-default / 15-GB-tuned mechanisms at 10.7 GB

| mechanism | flag / source | state in shipped config | 10.7 GB consequence | verdict |
|---|---|---|---|---|
| Clairvoyant replay / Belady eviction | `SPLASH_EXPERT_ORACLE_ROUTES/PREFETCH/EVICT`, `ExpertOracle.hpp:3-11,131-149`, `ExpertStore.cpp:3778-3788` | built, **off**; fired once @4950M (`oracle49_1`) | 7,101–8,208 mismatches/turn, median 9.13 vs 9.865 greedy / 9.65 trace (MEASURED below) | **DIAGNOSTIC, INVALID** — Idea 1 |
| Trained predictor / cold-score prefetch | `SPLASH_EXPERT_PREDICTOR_ADMISSION`, `…_BYTES` (default 256 MB), `ExpertStore.cpp:3789-3796`; `ColdScorePredictor.cpp:169-177` | built, **off**, never run at IQ3_S/10.7 GB | needs a 256 MB shadow buffer + an IQ2_XS/Q2_0 target quant guard (`ExpertStore.cpp:3811-3818`); 10.46 GB idle footprint (`oracle49_1/footprint-idle.txt:3`) leaves no headroom; ceiling ≤19.7 tok/s (`FACTS.md:36-38`) | **KILL** (memory + identity + dead predictor family `FACTS.md:114-115`) |
| Verify-exploration knobs | `VERIFY_EXPLORE_CYCLES`, `VERIFY_REFIT_CYCLES`, `VERIFY_PRIOR`, `VerifyBudget.cpp:85-112,207-210` | unset | sampled cycles capped at 4 rows (`VerifyBudget.hpp:77`); exploration adds 0.054 rows/cycle → ≈+0.003 tok/s (DERIVED: 0.054×5.71×2.405 MB×0.48×0.142 ms/MB), and starving the cost fit is a risk | **INERT / negative** — no A/B slot |
| `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` | `VerifyBudget.cpp:99-100`; `sampling.metal:1551-1571`; `Runtime.cpp:2722-2736` | built, **off**, never live-tested @10.7 GB | exact prefix-stop rule; replay shows +5% rows → ≈−4% tok/s (`w1-L15-arch.md:5,26,36`) | **OWNED BY L10/L14** — de-duped |
| `SPLASH_MOE_TILE` unshipped variants (`register`, `nm`, `c128`, `b2`, `b2_c128`) | `ops/MoE.hpp:339-352` | shipped `staged` (`splash-chat:27`) | `register` rejected: Q2_0 K=640 not ÷256 (`w0-F8e-c.md:146`); `nm` −9–23% (`w1-L23-arch.md:17`); `c128/b2/b2_c128` +0.4/−1.7/−2.5% inside spread at 15 GB (`w0-F8e-b.md:60`) | **KILL** (fixed-compute L25; same IQ3_S formats at 10.7 GB) |
| `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle` | `ExpertExecution.hpp:11-21` | default/shipped `awake` | alternate measured slower: 14.74 vs 13.61 tok/s (`w0-F8e-c.md:171`) | **DEAD** |
| Packed merge / piece sizes | `SPLASH_PACKED_MERGE`, `SPEC_PIECE_BYTES`, `DEMAND_PIECE_BYTES`, `PackedMerge.hpp:11-42`; `ExpertStore.cpp:1752,1762-1772` | built, **off** | killed @11.46 GB (11.95/11.52 vs 12.09–12.34) and @15 GB (merge −35%, pieces −2/−5–7%) (`w0-F8c-a.md:55`, `w0-F8e-c.md:173-175`) | **DEAD** |
| `SPLASH_EXPERT_CACHE_ROWS` | `ExpertStore.cpp:370-384,618,645-654` | unset (kCycleRows=32) | `makeGeometry()` already forces `streamAll=true` at 4950M; slots come from the budget (2362, `FACTS.md:53`), not the floor → no steady byte change | **NO-OP** (D05/D06 dead, `72 tasks.md:34-37`) |
| Prefetch / read-ahead knobs (`PREFETCH_LIMIT`, reader counts, `READ_AHEAD=bounded:N`, `EARLY_AHEAD`, `DEFER_AHEAD_WAIT`) | `ExpertStore.cpp:1076,1995-2025,2146`; `ExpertReadAhead.hpp:42-59` | shipped 10/8/6/baseline/1/1 (`splash-chat:28-32`) | all killed or noise; D30: hit +5 pt, tok/s flat (`FACTS.md:25,114,121`) | **DEAD / L39–L40 owned** |
| `SPLASH_EXPERT_CACHE_POLICY` / `LRFU_HALF_LIFE` | `ExpertCachePolicy.hpp:25-45`; `ExpertStore.cpp:1099-1101` | shipped `lrfu`, half-life unset | ≤0.5 pt hit ≈ +1% tok/s bound (`w1-L01-arch.md:17`) | **L01 owned** |
| `SPLASH_EXPERT_DECODE_BYTES` (I1/D23 lend prefill scratch) | `splash-chat` (not set); `72 tasks.md:17-19` | off | +0.39 tok/s inside spread, cache grows→shrinks each turn, peak +1.8 GB | **DEAD** |
| Built measurement hooks (`SPLASH_EXPERT_SERVICE_TIMING`, `SPLASH_EXPERT_SLOT_TRACE`) | `ExpertServiceTiming.hpp:8-17`; `ExpertStore.cpp:100-104,1880-1887,1931` | **off**, never enabled at 10.7 GB | aggregate queued/service ns + per-read `read_start`/`read_finish` timelines; can first measure SSD busy % and overlap h (`FACTS.md:148-149`) | **GATE, OWNED BY L17/L38-inte/L32** — de-duped |
| `SPLASH_DECODE_MODE=target-only-greedy` | `NativeArguments.cpp:126-132` | unset (dflash) | correctness control forcing deterministic greedy decode — the config a valid oracle replay needs | used in Idea 1 |

## Idea record

### IDEA 1 — Repair the oracle-replay contract before booking the Belady line in the R6 stack

- **lens / stance:** L38 / archaeologist — a fully-built, flag-gated mechanism whose only
  10.7 GB firing produced the opposite of its intended bound.

- **mechanism:** `SPLASH_EXPERT_ORACLE_ROUTES=<routes.jsonl> SPLASH_EXPERT_ORACLE_EVICT=1`
  already wires a clairvoyant `SlotRecycler::nextUse` callback into the shipped engine
  (`ExpertStore.cpp:3778-3788`; `ExpertOracle.hpp:115-125`). The saved
  `69…/t3/oracle/routes.jsonl` (81,850,844 B, MEASURED `ls`) is in that format. But
  `ExpertOracle.hpp:3-11` requires a replay of an *identical greedy* run: routes are aligned by
  per-block cursor and `observe()` compares sorted live vs expected expert sets, counting a
  mismatch when they differ (`:131-149`). The saved firing used `--verify-rows auto`
  (`oracle49_1/server.log:13`), which makes sampled routes run-dependent, and produced
  `oracle route mismatch: block 0 route 8 live 28 experts, oracle 18` (`:19`) plus
  7,101 / 8,208 / 6,000 / 6,624 mismatches in turns 1–4 (MEASURED: `status_delta` of
  `oracle49_1/result.json`, re-parsed this session). Fix the harness, not the engine:
  replay with `SPLASH_DECODE_MODE=target-only-greedy` (`NativeArguments.cpp:126-132`) or a fixed
  verify count and the exact prompts that produced the trace, and assert
  `oracle_mismatches == 0` before reading hit rate/tok/s. If determinism is unreachable under
  the shipped sampled metric, book the Belady number as offline-sim-only and drop it from
  R6.

- **exact because:** diagnostic replay changes only which arena slots are recycled/prefetched;
  routing, weights, quantisation, token ranking and `u·q < p` acceptance are untouched
  (`ExpertOracle.hpp:7-8`). It cannot ship as a speed feature — it needs the future. The
  *measurement's* exactness gate is `oracle_mismatches == 0`; otherwise the measured
  "Belady" is a corrupted policy, not a bound.

- **memory delta:** 0 MB to steady footprint. Per-(block,expert) next-use lists are host
  RAM only (`ExpertOracle.hpp:85-89`), no Metal buffer, no Cached Files, no wired growth.
  The firing's idle footprint was 10,455,257,504 B ≈ 10.46 GB
  (`oracle49_1/footprint-idle.txt:3`), under the 10.70 GB guard (`FACTS.md:17`).

- **gain arithmetic:** **0 tok/s direct.** It gates the largest single line in the frame:
  Belady @2362 = 74.2% hit → 409×0.258 = 105.5 reads/token → ≈254 MB/token →
  14.76 + 0.142×254 = 50.8 ms/token → **≈19.7 tok/s** (DERIVED, `FACTS.md:36-38`);
  the calibrated frame gives **19.0** (`FACTS.md:143`). That is +6.8–7.5 over BASE 12.19
  but **4.7–5.4 short of 24.4**. The only in-engine attempt is MEASURED negative: median
  tgs 9.13 (oracle) vs 9.865 (greedy control) and 9.65 (trace-only control); step tgs from
  the three `result.json` files: greedy 10.11/9.62/10.12/8.76, trace 9.82/9.48/10.16/8.30,
  oracle 10.05/8.87/9.39/7.20. Do not book +7 tok/s from this hook without the gate.

- **dead-list check:** closest dead ideas are "Belady hook — diagnostic only, requires the
  future" (`w1-L01-arch.md:18`) and the replacement-policy kills (`FACTS.md:114-115`; LRFU/
  frequency/hot-pin). Changed condition, with numbers: neither prior report cites any live
  firing; a firing exists (`oracle49_1/*`) and is *invalid* (up to 8,208 mismatches/turn,
  −0.53 to −0.74 tok/s vs controls). This is not a re-proposal of a causal policy — it
  lowers confidence in an already-quoted bound and supplies a zero-build falsification gate.
  No new hardware, no memory growth, no rule bend.

- **cheapest offline test:** **already run (no model, no build)** — re-parsed `status_delta`
  `streamed_experts.decode.oracle_mismatches` (null/null/7101+ for greedy/trace/oracle) and
  per-step `tgs` of the three saved `result.json` files, values above. Falsifier: a
  deterministic replay with `oracle_mismatches == 0` that fails to beat its trace-only
  control refutes the bound in-engine; one that beats it confirms the offline sim at 10.7 GB.
  (Source-level byte-compatibility of `routes.jsonl` record 0 with `ExpertOracle::addLine`
  was also checked by the earlier L38 pass; stream the 81.8 MB file with `grep -m 1`, never
  load it whole.)

- **confidence:** **med** — the negative finding is MEASURED and unambiguous; whether a
  mismatch-free replay is achievable under the shipped sampled metric is unproven, and the
  oracle is not deployable either way. Value is in correcting the stack forecast, not in
  adding tok/s.

## Why zero deployable ideas (explicit reasoning for the coordinator)

1. The shipped launcher already sets every measured performance flag; the best untested
   flag in the earlier 69 audit was `TOKEN_TABLE=3` at +2.9% (DERIVED), live-rejected at
   11.91 vs 12.19 tok/s (`splash-chat:41`, `w0-F8c-a.md:60`).
2. Frame bounds leave no flag-only room: all fixed work → 14.7, all SSD at 6.69 → 15.3,
   stack of best levers → 23.1 tok/s (`FACTS.md:138-142`). The largest remaining line
   (Belady) is non-causal and, per Idea 1, not even measurable with the saved trace under
   the sampled preset.
3. Every off-default flag that touches `G/R/f/B` is shipped, killed by name, or owned by
   another lens; re-proposing violates the dead-list rule (`spec.md:38-39`).
4. Genuinely new archaeological facts with no speed claim: the invalid oracle replay
   (Idea 1) and the 287 MiB banked by the default-on embedding stream
   (`oracle49_1/server.log:8`) — the latter is a memory-reshuffle lead for L02/L43, not a
   10.7 GB speed switch.

**Recommendation:** do not schedule an L38 flag A/B. Carry Idea 1 as a no-cost sanity gate
on the R6 stack forecast; leave SSD-busy/overlap measurement to L17/L32 and the embedding
bank to L02/L43.
