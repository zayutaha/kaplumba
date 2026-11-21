# L40 — interactions / archaeologist (w1-L40-arch)

Read mode; no engine or model run, no file edited except this report. All engine paths are in
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (HEAD `dfcca31`) unless stated.

### IDEA 1 — Cap speculative read-ahead groups with the shipped `bounded:N` mode at 10.7 GB
- lens / stance:
  L40 (shipped flags that hurt at the smaller arena) / archaeologist: the cap is fully implemented and unit-tested
  but never enabled in the shipped config — `splash-chat:28` uses `SPLASH_EXPERT_READ_AHEAD=baseline`.
- mechanism:
  `SPLASH_EXPERT_READ_AHEAD` has three modes (`runtime/model/ExpertReadAhead.hpp:12-17,42-55`): `off`, `baseline`
  (unbounded speculative groups), and `bounded:N` (cap on speculative groups per batch). The cap is applied at
  `runtime/model/ExpertStore.cpp:2950-2966`, specifically `:2953-2955`:
  `if (speculative && mode==Bounded && groupsStarted >= maxSpeculativeGroups) break;`. It bounds **only** the
  speculative next-block batch; same-block demand continuations are uncapped (`dev/tests/engine/expert_store_test.mm:534-548`,
  added in commit `284993e "spec/splash-exact-throughput: T15b bound prefetch"`). Change is flag-only: set
  `baseline → bounded:5` (or `bounded:6`) in `~/.kaplumba/bin/splash-chat:28`. No engine code, no kernel, no new
  memory. At 10.7 GB the read-ahead is capped by `PREFETCH_LIMIT=10` (`ExpertStore.cpp:2146,2394,3517`), not by
  staging `room` (`ExpertStore.cpp:2948-2949`), so the new bound is genuinely binding.
- exact because:
  Read-ahead only fills the staging buffer with guessed experts; the exact pass re-routes and verifies every active
  row and demand-reads anything missing (`ExpertStore.cpp:2011-2018,2057-2075`; `ExpertLookahead.hpp:3-8` states all
  provisional buffers are rewritten before the exact pass reads them). Removing a guessed read cannot change a token
  or a probability. The existing unit test checks "resident output parity" for `off/baseline/bounded:1/bounded:4`
  (`expert_store_test.mm:486,548`).
- memory delta:
  0 MB in the 10.7 GB ledger (FACTS.md:50-62). Fewer speculative bytes in staging at any instant; `Cached Files` can
  only shrink, which the rules permit (spec.md:32 forbids growth only). Arena slots, KV, drafter, dense weights all
  unchanged.
- gain arithmetic:
  MEASURED (from saved `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json`, `status_delta`
  summed over the 4 steps — command used: `python3` sum of `streamed_experts.decode.read_ahead_timing.speculative.*`):
  `speculative.read_bytes = 383,496,552,448 B (383.50 GB)`, `useful_bytes = 302,715,584,512 B`,
  `unused_bytes = 80,780,967,936 B (80.78 GB = 21.1% of prefetch, 12.4% of all 650.76 GB reads; FACTS.md:13)`.
  Group counts: `decode.read_ahead = 180,215`, `decode.prefetched = 141,607` → `38,608 unused groups = 21.4% of
  speculative groups` (MEASURED). With 670 decode cycles × 48 blocks, that is ≈5.6 speculative groups/block; a
  `bounded:5` cap removes ≈0.6–1.2 groups/block (DERIVED).
  If the removed groups are the low-ranked tail and are mostly the unused ones (GUESS — needs the offline rank test
  below), the run saves a large fraction of 80.78 GB = **58.7 MB/token** (DERIVED: 80.78e9 / 1377 tokens).
  Using the calibrated flags-on relation `wall/token = 14.76 + 0.142·MB` (FACTS.md:24): full removal →
  `14.76+0.142·(472.6−58.7) = 73.5 ms/token → 13.6 tok/s`; FACTS.md:141's `−12.4% bytes → 13.2 tok/s` gives the
  lower end. Half removal → 12.6–12.9 tok/s (DERIVED). **+0.5 to +1.4 tok/s, not 2x**, stackable with every byte
  lever; it attacks one of FACTS.md:146-147's three named levers ("cut wasted bytes").
  Supporting MEASURED (15 GB-era config, not 10.7 GB): `35-late-prediction-rescue/implementation_notes.md:30-44`
  — speculative batch lead p50 1.24 ms < batch makespan p50 1.37 ms; 76.7% of batches have a late last read; 32.9%
  of speculative reads finish after their consume time; 34.5% of speculative bytes late. A tail group is therefore
  the natural place for the waste to live. At 10.7 GB demand misses are larger (hit 52%, FACTS.md:14), so the queue
  ahead of a tail read can only be longer (GUESS — direction only, unmeasured).
- dead-list check:
  Closest kills: "Prefetch limit 14 / lower limit sweep" — `work/w0/w0-F8e-b.md:23`: 15 GB, limits 10/6/3 →
  14.71/14.47/14.68 tok/s, all inside noise; `69-ten-gb-no-loss/implementation_notes.md:337`: 10.7 GB,
  `PREFETCH_LIMIT=16` 12.41 vs 12.09/12.34, noise; "read-ahead always on" `w0-F8e-b.md:13` (96% hit, 90% of
  prefetch unused, no gain); `w0-F8a-a.md:31` "reader count" kill. Changed condition: those knobs changed the
  *ranking depth* or reader count of speculative reads, whereas `bounded:N` imposes a hard cap on the number of
  speculative groups; and the 10.7 GB config has **21.1% of all reads unused** at **52% hit** (MEASURED above and
  FACTS.md:13-14) versus 70–96% hit in the 15 GB sweeps. The cap was implemented and parity-tested but never
  measured live at 10.7 GB; no earlier test named this flag at this memory size (searched `spec/**`, only older
  harnesses use `bounded:4`, e.g. `spec/splash-memory-trim-r9/evidence/t1_run.sh:7`).
- cheapest offline test:
  (a) Free, already done: the BASE_1 counter sums above prove the pool of waste (58.7 MB/token upper bound).
  (b) To prove the tail is the waste: replay a saved 10.7 GB decode with `SPLASH_EXPERT_SLOT_TRACE` on
  (`ExpertStore.cpp:3000-3007` emits `read_ahead_start` with `source_route/block/expert/speculative`, `:1880-1887`
  emits `read_start`, `:3475-3483` emits `repack_submit`). Give each speculative group an increasing rank within
  its batch; mark it consumed iff a `repack_submit` for the same block+expert follows before that batch retires.
  Plot unused bytes by rank. Proven if ≥70% of unused bytes sit in ranks >5. Sabotage: reverse the rank field
  (tail-first) — the script must then report ≈0 tail-removable bytes and the cap must show no predicted gain; if
  it still reports a gain, the script is broken. No model load, no build; pure parsing of an existing trace.
  If no 10.7 GB slot trace is saved, the test is NOT RUN and the cap stays a cheap flag-only A/B candidate.
- confidence:
  med-high for mechanism and exactness (flag + parity unit test exist); med for the gain size — the upper bound is
  measured, the removable fraction is GUESS until the rank test runs.

### IDEA 2 — Turn early next-block read-ahead off at 10.7 GB (flag-only A/B, not yet a plan)
- lens / stance:
  L40 / archaeologist: `SPLASH_EXPERT_EARLY_AHEAD=1` (`splash-chat:30`) was added to fill SSD idle gaps in the 15 GB
  config. With `PREFETCH_LIMIT=10`, `AHEAD_READERS=6` and a 48%-miss arena, starting the speculative batch alongside
  the current block's demand reads (`ExpertStore.cpp:2144-2171`, gated at `:3456-3463`) can only queue tail reads
  behind larger demand work; `SsdReaders.hpp:9-12,258-263` gives demand priority but does not stop speculative
  readers already busy. `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` (`:2024-2031`) only defers the host wait, not the bytes.
- mechanism:
  Set `SPLASH_EXPERT_EARLY_AHEAD=0` so the next block's prediction is planned after the current block's demand is
  staged (`ExpertStore.cpp:3493-3544`) instead of concurrently with it. Flag-only; no code.
- exact because:
  Changes prefetch timing only; exact routes, reads and verification are unchanged (same argument as Idea 1).
- memory delta:
  0 MB.
- gain arithmetic:
  The bytes pool is the same measured 80.78 GB / 58.7 MB/token (upper bound → 13.6 tok/s). Direction of the change
  is ambiguous: it removes late/queued speculative bytes but also removes the overlap the flag was built for.
  MEASURED at 15 GB-ish config: lead p50 1.24 ms vs makespan 1.37 ms and 76.7% late batches
  (`35-late-prediction-rescue/implementation_notes.md:30-44`); `splash-ssd-fill-gaps/implementation_notes.md:33,37`
  says total in-flight is already ≤8 readers and the device is saturated when the engine waits. Net gain is GUESS,
  bounded by +1.4 / −? tok/s; cannot be costed from FACTS without a 10.7 GB SSD-busy measurement (FACTS.md:149 says
  NOT FOUND).
- dead-list check:
  Closest: "idle-turn-prefetch" / "reader count" (`README.md:18,28`; `w0-F8a-b.md:31`) and "read-ahead always on"
  (`w0-F8e-b.md:13`). Changed condition: those added prefetch or readers; this removes early concurrency at 52% hit
  and 12.4%-unused reads, a regime none of them were tested in. No prior `EARLY_AHEAD=0` A/B at 10.7 GB found
  (searched `spec/**`; `69…/implementation_notes.md:330-338` tested readers/limit/merge only).
- cheapest offline test:
  From the same slot trace, compute for each speculative batch `lead = demand stage start − speculative submit` and
  `makespan`; count bytes whose `read_start/finish` lands after the consumer stage. If ≥30% of speculative bytes are
  late at 10.7 GB, run the flag-only A/B; otherwise kill. Sabotage: shift all `read_start` timestamps earlier by 1 ms;
  the late-byte counter must fall toward zero — if it does not, the parser is broken.
- confidence:
  low: exactness and zero memory are certain, but the direction of the speed effect is unmeasured and the flag has
  never been A/B'd at 10.7 GB. Treat as a diagnostic candidate, not a plan input.

## Other archaeology (checked, not proposed)
- `ExpertLookahead.hpp:120-126`: `SPLASH_LOOKAHEAD_CHAIN=router` is a **15 GB measurement** (router 15.7 vs full
  14.6 tok/s, "coarser routes read ~20 MB/token more"). At 10.7 GB bytes cost 0.142 ms/MB (FACTS.md:24), so the
  20 MB is worth ~2.8 ms/token (DERIVED) — but full also adds the duplicated front-half GPU work that made it
  slower at 15 GB. Net sign unknown; no offline evidence. Not proposed as an idea.
- `ExpertLookahead.hpp:20-30,76-102,107-118`: depth default 1, deep limit 8, deep in-flight 16, rows 8 and
  `CHAIN_MOE` default on are all flag-gated. Depth>1 is on the dead list (`README.md:28`, `w0-F8a-a.md:35`:
  +25 ms/cycle GPU / slower); `LOOKAHEAD_WAIT_US` default is 4000 µs via `ExpertStore.cpp:272-276` (the
  `1000000` at `:2361` is the maximum, not the default — checked with `git show 61474c70`), already measured
  +0.31 tok/s and −25 MB/token at 15 GB and shipped.
- `SPLASH_LOOKAHEAD_REUSE_DOWN=1` (`ExpertLookahead.hpp:149-155`, `MoE.cpp:524-525`): exact — the exact pass skips
  down projection only for tiles whose down was already computed with the same kernel and inputs
  (`MoE.hpp:456-459`). Its 15 GB A/B was noise (`w0-F8a-a.md:77`: 14.67 vs 14.32); at 52% hit the saving is smaller.
  Not a new lever.
- `SPLASH_EXPERT_PREDICTOR_ADMISSION` / `SPLASH_EXPERT_TOKEN_TABLE` (`ExpertStore.cpp:3757-3822`, `:1109-1110`):
  flag-gated off; when on, early-ahead is disabled (`:3458`). Token-table prefetch is killed (`README.md:15`),
  speculative-admission isolation is −3 to −13.5% (`README.md:36`). Not proposed.
- `ExpertStore.cpp:1872-1874,386-395`: speculative reads are non-cacheable only when `READ_CACHE=0`; shipped
  `READ_CACHE=1` deliberately caches read-ahead pages so the later demand read is a memory copy. Turning caching off
  for the speculative tail would remove the +1.72 tok/s page-cache L2 benefit (`FACTS.md:88`) — a likely net loss,
  so not proposed.
