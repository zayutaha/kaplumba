# W1 L08 — Prefill/decode interplay inside a turn — stance: archaeologist

## Verdict: 0 idea records

Every mechanism in `wt-59-t4i` (HEAD dfcca31) that couples a turn's prefill to the following decode is either already ON in the shipped 12.19 tok/s config, TTFT/state-only, or a family with a measured kill. The one genuinely untested micro-variant (give the final prefill row's LRFU claims a decode vote) is bounded by **≤+0.46 tok/s** even if it lifted the hit rate by the best *live*-measured amount (+2 pt) on **every** token — vs the +12.21 tok/s required (`FACTS.md:31-33`). No R3 record survives, so no R4 kill agent should be spent here.

## What prefill actually evicts (mechanism, with source)

1. **Prefill claims cast no LRFU vote.** `ExpertStore.cpp:1584` calls `claim(..., chunk, phase == ops::MoePhase::Decode)`; for `Prefill` the vote flag is false. `SlotRecycler.hpp:106-107,121` and `SlotRecycler.cpp:105-120,129-134` show an unvoted key stays unscored (−inf potential) and `lowestScore()` selects it first. So experts a prefill brings in are the *first victims* of the next decode claim. (45 notes:8 states the same, MEASURED observation.)
2. **The prefill scratch is paid out of the expert arena.** `Runtime.cpp:666-694`: `lendSlots(need − plannedPrefillBaseline + 256 MiB, ..., stagingPlaces=320)`; `ExpertStore.cpp:4772-4819` drops slots in each streaming pool in proportion, up to 90% (`:4790`), never below `expertsPerToken×4 = 40` (`:4791-4798`), and "the experts of the slots past the new counts leave the cache" (`ExpertStore.hpp:257-260`). `restoreLentSlots` (`:4822-4832`) adds the slots back **empty**; `shrinkExpertArena` explicitly notes "the cache contents are not kept (release() clears slot ownership)" (`Runtime.cpp:726-731`). The arena at reply start is therefore the kept fraction (~10% freed during a long prefill), refilled by the prefill's own routes.
3. **`SPLASH_PREFILL_SLOT_MARGIN=8` (shipped, `splash-chat:43`) makes this maximal.** `RuntimeArenas.hpp:105-121`: rows = (minSlots − margin)/expertsPerToken = (58 − 8)/10 = 5 (`42/implementation_notes.md:10`). A 5-row command routes up to 50 distinct experts per layer into a 58-slot pool, leaving 8 spare (45 notes:8). It was tuned **for TTFT only**: 126/250/892-token TTFT −29%/−43%/−47%, and decode tg/s "same within spread" (42 notes:12-14, MEASURED, ABAB×3). Reverting to margin 32 buys no decode gain and gives back 30–47% of TTFT.

## Archaeological inventory (shipped `splash-chat:25-48` vs source)

| Mechanism | Code | Gating | What it does at 10.7 GB | Lever for decode? |
|---|---|---|---|---|
| `PREFILL_SLOT_MARGIN=8` | `RuntimeArenas.hpp:105-121` | ON (`splash-chat:43`) | 5 prefill rows/cmd, 50/58 slots claimed; TTFT-tuned | No — live tg/s flat (42 notes:13) |
| `PREFILL_EXPERT_MAJOR` + subsets | `PrefillExpertMajor.hpp:8-17`, `ExpertStore.cpp:4142-4151` | default ON | Command rows no longer bounded by slots; scratch lent from arena | Already shipped; no unclaimed lever |
| `PREFILL_CARRY_AHEAD` | `ExpertStore.cpp:452-464` | default ON (spec 55 default) | Keeps long-command read-ahead groups across subset plans, into decode | Already shipped; 52 notes:56, spec 55 T1 |
| `PREFILL_LIVE_LAST` | `PrefillExpertMajor.hpp:19-28` | default ON | Last layer routes only each sequence's last row; no blind read-ahead | Already shipped |
| `PREFILL_DEEP_AHEAD` | `ExpertStore.cpp:465-473` | **OFF** (only value=="1") | Prefill-subset read-ahead through free staging | Prefill-only; bounded ≤0.7% total (58 notes:64). No decode-byte path |
| `PREFILL_LOOKAHEAD_LAYERS=2` | `PrefillExpertMajor.hpp:30-41` | default 2 | "so PCIe SSD streaming overlaps GPU" — tuned for a different bus | Prefill TTFT only; L20 already classed it out of scope (`w1-L20-arch.md:23`) |
| `PREFILL_STAGING_PLACES=320` | `Runtime.cpp:683-690` | default 320 | Lend grows staging during prefill only, restored after | No steady effect (`w1-L23-arch.md:21`) |
| `EXPERT_DECODE_BYTES` + `armExpertArenaGrowth` / `shrinkBeforePrefill` | `ExpertDecodeBudget.hpp:58-80`, `Model.hpp:906-908`, `ModelFactory.hpp:156-159`, `Runtime.cpp:726-754` | **OFF**, half-built | Intended to grow arena at decode and shrink before prefill | Dead: D23/D06; grow skipped whenever `slotsLent()!=0` (72 tasks.md:35-36), peak +1.8 GB (72 tasks.md:18). Also L02's claim |
| `EXPERT_WARMUP` | `ExpertBlockPolicy.hpp:57-64`, `Bootstrap.mm:249-257` | OFF | Fixed-prompt warmup at **boot**, not per turn | No reply-start path |
| `IDLE_REPLAY` / `KEEP_LANE` / `TYPEAHEAD` | `Engine.hpp:84-99`, `splash-chat:37,70-71` | ON | Cross-turn state/TTFT; `KEEP_LANE` not bit-exact | L07 already ruled out (`w1-L07-arch.md:11-14,36`) |

## Dead-list check (closest kills, all with changed-condition test)

| Kill | Number / reason | Source | Changed condition since kill? |
|---|---|---|---|
| 45(a) / P23 `SPLASH_PREFILL_PROTECT_DECODE=N` | first-64 hit ≤2 pt; 8.65 vs 8.80 tok/s (−0.15, inside spread); TTFT +12.7%/+10.5% | `70/SIXTY_LOG.md:455-460`; `72/../w0-F8d-b.md:46`; `FACTS.md:115` | **None** — same 10.7 GB config, same LRFU vote=false mechanism |
| 72 D23 (I1 lend scratch to arena) | +0.39 tok/s inside spread; cache grow→shrinks each turn; peak +1.8 GB | `72/tasks.md:17-19`; `FACTS.md:26,121` | None; `slotsLent()!=0` still skips the grow |
| 72 D06 (right-size scratch + lend) | resting footprint 10.69→10.65 (noise), +0.05 tok/s inside spread | `72/tasks.md:34-37` | None |
| 14 / 17 hot-pin, LFU, layer-aware | hot pins −7.5 hit pt; prefill-hot ≠ decode-hot | `README.md:18,21`; `w0-F9-c.log:398` | None — and my variant pins by *position* (final row), not frequency, but its bound is still ≤2 pt live |
| 42 margin-32 revert | TTFT +30–47%, decode flat | `42/implementation_notes.md:12-14` | None |

## The one untested micro-variant, pre-killed by arithmetic (no R3 record)

**Mechanism:** in `ExpertStore.cpp:1584`, pass `vote=true` for the routes of the final prefill command's last row (the rows already isolated by `prefillLiveLast()`, `PrefillExpertMajor.hpp:19-28`), so the first decode claims do not evict the experts that the first decode token actually needs. ~5 lines, no new buffer.

**Exact:** it changes only LRFU victim order; the same weights are read and the same matvec runs → greedy tokens and the sampling distribution are unchanged. **Memory delta:** 0 MB.

**Gain arithmetic (DERIVED from FACTS):** best *live*-measured effect of protecting decode residency is +2 pt hit (45(a), above). 2 pt × 409 routes/token (`FACTS.md:14`) × 2.405 MB/read (`FACTS.md:70`) = 19.7 MB/token. At the BASE-effective 0.142 ms/MB (`FACTS.md:24`): 19.7×0.142 = 2.79 ms/token. On the 256 first-64 tokens of 4 turns (1377 tokens total, `FACTS.md:13`): 0.72 s saved → 12.29 tok/s (**+0.10**). Even applying it to *all* 1377 tokens (physically impossible for a reply-start-only change): 3.85 s saved → 12.65 tok/s (**+0.46**). The optimistic +5 pt sim figure gives +0.22 / +1.17 respectively. Needed: +12.21.

**Cheapest offline test (if the coordinator still wants it):** unit-test `SlotRecycler` with a synthetic prefill→decode claim sequence (no model): count first-64 decode hits with prefill `vote=false` vs `vote=true` for the final row; sabotage by inverting the victim order and require the count to move. Saved `routes.jsonl` cannot answer this — it is decode-only (28,416 `routes` records, all `phase:"decode"`; `inverse` is a layout slot, not a hit flag — verified by streaming the file).

## Note for R6

Carry **zero L08 contribution** into the forecast. The prefill/decode cache interaction is already at its measured best in the shipped config (`CARRY_AHEAD` + `LIVE_LAST` + `MARGIN=8`); the arena-growth half-built path is a dead, memory-growing family (D23/D06) and belongs to L02 if revived at all.
