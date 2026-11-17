# P2 R9b historical route ledger

## Provenance and status

This ledger uses **HISTORICAL** inputs only: committed T9/T10/T11 captures and the read-only source checkout at commit `681fb7b35eef426cbb45bd4c6ccce73c06809454` (commit identifier, not a measured quantity). Re-check every conclusion against the fresh P0 ledger before any decision. It is not the P0 route ledger.

Every input number has a source tag. Every arithmetic result has a `DERIVED` tag and formula. Every unresolved premise is `GUESS` with its reason. `MEASURED` means recorded in a source log or code/config (not necessarily a model-run measurement); simulation outputs are never described as GPU measurements. Historical model values based on random uniform-routing draws are labeled `DERIVED (simulation)`.

`route-trace.jsonl`, `request-preflight.txt`, and `trace-run/` already exist in this directory but are untracked and have unknown provenance. They were not used as authoritative route/chunk inputs. Any numbers in those artifacts, if consulted later, must remain `UNVERIFIED` until P0 confirms provenance and reruns/reconciles the ledger.

## A. Chunk vector

- `MEASURED (historical note)`: paste5k was recorded as **4,788 tokens**, and the old T9 model used that value (`implementation_notes.md:297-300`; repeated at `:724`). This is not the frozen P0 prompt.
- `MEASURED (P0 spec statement, not a committed route capture)`: P0's frozen prompt is **4,713 tokens**, with `cached_tokens=0` (`spec/prefill-800-implementation/p2-r9b/spec.md:7`). Its chunk vector is not established by the committed historical T9/T10/T11 captures.
- `MEASURED (source configuration)`: `ExecutionLimits::prefillTokenBudget = 2048` (`~/.kaplumba/dev/wt-58-int/runtime/model/Model.hpp:584-598`). `Runtime::preparePrefill` fills each chunk greedily up to `prefillArena->chunkRows()` and opens another chunk only when the current chunk is full (`Runtime.cpp:2197-2215`). In the historical ExpertMajor configuration, `RuntimeArenas.hpp:173-184` sets the chunk rows to **2048** (`:181`).
- `DERIVED (HISTORICAL vector used below)`: use the T9/T11 historical paste5k length, not P0's frozen length: `4788 = 2048 + 2048 + 692`, so the vector is **[2048, 2048, 692]**. Formula: first `min(4788,2048)=2048`; second `min(4788-2048,2048)=2048`; remainder `4788-4096=692`. This is the vector underlying the T9 padding simulation. It is not asserted to be P0's vector.

## B. Per-expert route counts

No committed capture gives a per-expert histogram for the real paste5k routes. The T9 notes explicitly mark the real 2048-row paste5k per-expert histogram unknown because no dump existed (`implementation_notes.md:340-343`). T9's `decomp.log` has measured synthetic/probe distributions at 2048 and 603 rows, but those are not the real prompt's route vectors (`evidence/t9/decomp.log:1-4,41-44`). The T9 padding CSV is a 20-draw uniform-routing simulation, not committed real-prompt routing (`padding_sim.csv:1-6`). Therefore actual per-expert counts for each historical chunk are **missing**; none are invented here.

`GUESS (illustrative only; do not use for the ledger's authoritative counts)`: uniform top-10 routing across 512 experts would have expected `rows * 10 / 512` routes per expert. Inputs `top_k=10` and `experts=512` are `MEASURED (historical T9 model parameters)` in `implementation_notes.md:277,297-300`; the uniform distribution is only the simulation assumption. This gives expectations, not integer counts: per 2048-row chunk `2048*10/512 = 40`; per 692-row chunk `692*10/512 = 13.515625`; whole 4788-row prompt `4788*10/512 = 93.515625`. These expectations do not determine padding because each expert's integer route count and tail are needed.

## C. Tile padding

`MEASURED (code)`: historical listed expert tiles are **32 rows**; `moe_listed_rows` rounds each tile's live rows upward in **8-row** increments, with runnable sizes 8/16/24/32 (`moe_gguf.metal:503-514`). `moe_item_rows` applies that rule to a single tile or the second tile in a paired item (`:516-529`). T9's pre-T11 rule used 8/16/32-row tail dispatch, while T11 changed the listed gate/up and down tails to 8/16/24/32 (`implementation_notes.md:836-840`; `evidence/t10/t11-tail8-from-chunk-wt.patch`). T11 is in the `681fb7b` source lineage per the supplied source description; do not add its savings again.

For an expert with `n` routes in one chunk, a 32-row descriptor holds up to 32 live rows. Pre-T11 executed rows were `ceil(n/32)*32` (with the final tail dispatched at 8/16/32); T11 executed rows are `floor(n/32)*32 + ceil((n mod 32)/8)*8` (zero remainder contributes zero). Padding is executed minus live rows. For a chunk, sum over experts; for pre-T11, total padded rows are the sum of per-expert 32-row rounds. T11 leaves descriptor tile count unchanged but can lower the executed matmul rows of a partial final tile.

Hand-check examples, explicitly illustrative rather than observed route counts:

- `DERIVED (example, n=17)`: pre-T11 `ceil(17/32)*32 = 32` executed, padding `32-17=15`; T11 `ceil(17/8)*8 = 24` executed, padding `24-17=7`; T11 saves `32-24=8` executed rows.
- `DERIVED (example, n=35)`: pre-T11 `ceil(35/32)*32 = 64` executed, padding `64-35=29`; T11 `32 + ceil(3/8)*8 = 40` executed, padding `40-35=5`; T11 saves `64-40=24` executed rows. There are two descriptor tiles in either case (`ceil(35/32)=2`).

The real route counts needed to compute padding by `(chunk, expert)` are absent. The only committed aggregate comparison is the T9 uniform-routing Monte Carlo output below; it cannot be split back into exact per-chunk/per-expert integer vectors. All CSV numbers here are `DERIVED (simulation; 20 uniform-routing draws, not measured route counts)`, source `evidence/t9/padding_sim.csv:1-6` and summarized in `implementation_notes.md:297-310`:

| Historical configuration | Live routed rows | Executed rows | Padding rows | Padding / live rows | listed work items |
|---|---:|---:|---:|---:|---:|
| Current chunk vector, pre-T11 8/16/32 tails | 47,880 | 54,782 | `54,782-47,880=6,902` | 14.4% (CSV rounded) | 1,536 |
| Current chunk vector, T11 8/16/24/32 tails | 47,880 | 53,245 | `53,245-47,880=5,365` | 11.2% (CSV rounded) | 1,536 |
| One merged tiling over all chunks, pre-T11 | 47,880 | 50,670 | `50,670-47,880=2,790` | 5.8% (CSV rounded) | 1,024 |
| One merged tiling over all chunks, T11 tails | 47,880 | 49,698 | `49,698-47,880=1,818` | 3.8% (CSV rounded) | 1,024 |

`DERIVED (simulation)`: each value in the padding-rows column is executed rows minus live rows. `MEASURED (T9 model parameter)`: total live routed rows `47,880 = 4,788*10`, using the historical 4788-row prompt and top-10 model (`implementation_notes.md:277,297-300`). The CSV does **not** report exact chunk splits, exact tile descriptor totals, or exact per-expert counts. Its `items` column is listed kernel work items (512 expert items per chunk vs 512 for merged, with pairing), not a descriptor-tile count. Do not relabel it as tiles.

`DERIVED (simulation; source notes estimate only)`: T9 described current chunk descriptor allocation as approximately **3 x 1.15k tiles** and merged allocation as approximately **2.0k tiles** (`implementation_notes.md:318-319`; `plan.md:17`). This rounded estimate is not the CSV's per-chunk tile count. The implementation's hard workspace bound is computed by `moeMaximumTiles(rows, shape, tileRows)` (`MoE.hpp:178-183`); exact per-chunk realized tile counts require route histograms and are unavailable.

## D. Recomputed T9 estimate

All values in this section are `DERIVED (simulation)`, not GPU timing claims. T9's source table gives calibrated predicted MoE time of **4.35 s** for current pre-T11 chunking and **3.88 s** for merged pre-T11 tiling; difference `3.88-4.35 = -0.47 s` (`implementation_notes.md:305-307`). Its T11-tail variants predict **4.24 s** current chunked and **3.81 s** merged (`:308-310`). The T9 note says calibration was `4.348 s measured MoE / 3.79 s raw model = 1.149` (`:315-316`); this calibration is historical timing input, not measurement of cross-chunk tiling.

1. **T9 baseline merged gain before T11:** `3.88 s - 4.35 s = -0.47 s` (rounded source predictions). This is the old estimate on the T9 4788-token chunking/model.
2. **Work T11 already captured:** current chunked prediction changes `4.35 s -> 4.24 s`, or `4.24-4.35 = -0.11 s` (rounded T9 model). Separately, adding tails to merged config changes `3.88 s -> 3.81 s`, or `-0.07 s`. The old `-0.54 s` total (`3.81-4.35`) includes both the merged-tiling estimate and tail-rule savings against the old pre-T11 baseline; T11 is already accepted and must not be counted again.
3. **Remaining candidate gain after T11:** `3.81 s - 4.24 s = -0.43 s` for cross-chunk merging with T11 tails on both sides. Equivalent identity: `-0.54 s total hypothetical - (-0.11 s already gained on today's path) = -0.43 s` (rounding inputs). This is still the uniform-routing simulation, not a measurement, and it does not incorporate the missing P0 routes or P0's 4713-token prompt.

No source-supported single time-per-tile coefficient is established for this recomputation. T9's two-point fit is `T = 1.254 us * executed_rows + 6.61 us * items` and is explicitly a two-point model (`implementation_notes.md:293-296`); the aggregate simulation's calibrated totals above are the only basis used here. Keep tile/row savings separate from a measured speed result.

## E. Route ordering and scratch/live-range table

### Ordering

Current execution constructs and routes each prefill chunk separately: `Runtime::preparePrefill` fills chunk slots in order (`Runtime.cpp:2188-2229`), and `MoE::addRouting` writes that chunk's route selection and grouping arrays (`MoE.cpp:442-485`). The grouped route map points from descriptor tiles to grouped rows; gather reads `groupedRoutes`/`tileDescriptors` and writes `groupedInput`; listed gate/up reads that input and writes `expertIntermediate`; listed down reads the intermediate and writes `expertOutput`; combine reads expert outputs, `routeRows`, and routing weights (`MoE.cpp:610-634`; `moe_gguf.metal:534-645`). `ExpertStore::addSubsetLoads` visits a subset for each part, calls `addRoutedSubset` for each part, then advances to the next subset (`ExpertStore.cpp:4113-4189`). T10b describes the proposed group-level design as one cross-chunk tile map and grouped gather that selects the source chunk while retaining chunk-local input/state/cache/combine (`implementation_notes.md:864-875`; P2 plan `:3-15`). The candidate's exact route ordering and cross-chunk source selector are not implemented or verified.

### Formula inputs and limits

- `MEASURED (source)`: source T9 shape is hidden `H=2560`, intermediate `I=640`, 512 experts, top-k 10 (`implementation_notes.md:277`). T9's listed expert path uses 32-row tiles. The T9 model has one shared slice implied by the `MoeShape` default (`MoE.hpp:45-67`); **GUESS** that the historical T9 simulation used that same one-slice shape for memory comparison, since its capture does not state `sharedSlices`.
- `MEASURED (source)`: `moeMaximumTiles(rows)=min(rows*top_k/32 + experts, rows*top_k) + sharedSlices*ceil(rows/32)` (`MoE.hpp:178-183`). For the calculations below, use 32 rows/tile and one shared slice, yielding upper-bound tile counts, not route-observed tile counts.
- `MEASURED (source)`: `MoeTileDescriptor=12 bytes`, `MoeTileCount=28 bytes` (`metal/abi/MoE.h:36-47,141-148`); route/expert IDs and inverse rows are `uint32_t`, routing weights are `float`, and grouped activations/outputs/intermediates are `uint16_t` (`MoE.hpp:202-218`, `MoE.cpp:68-89`).
- `MEASURED (source)`: the ExpertStore page constant is `16 << 10 = 16,384 bytes` (`ExpertStore.cpp:295-302`). The scratch arena itself aligns tensors with `alignUp` (`RuntimeArenas.cpp:147-164`); this ledger applies the requested 16 KiB page rounding as a conservative comparison, not as a claim that each MoE arena view is an independent 16 KiB Metal allocation.

For each row count, use `routes=rows*10`, `tiles=moeMaximumTiles(rows,shape,32)`, `groupedRows=tiles*32`, `wide=max(H,I)=2560`. Listed staged path estimates: selected IDs `routes*4`; routing weights `routes*4`; descriptors `tiles*12`; tile count `28`; grouped routes `groupedRows*4`; inverse route rows `routes*4`; grouped input `groupedRows*wide*2` (maxed against router score scratch); expert intermediate `groupedRows*I*2`; expert output `groupedRows*wide*2`; grouped sums `0` for the staged path (the source only allocates them for non-staged Table16 plans, `MoE.cpp:79-89`). Page-round each nonzero field by `ceil(bytes/16384)*16384`.

The next tables are `DERIVED (upper-bound workspace sizing)` using **the chunk sizes from section A**, `H=2560`, `I=640`, top-k 10, 512 experts, one shared slice (`GUESS` above). This is code-sized workspace, not observed live route occupancy. Byte figures are page-rounded to 16,384 bytes. In each triplet, order is chunk 2048 / chunk 2048 / chunk 692.

| Scratch field | Byte formula before rounding | Page-rounded bytes/chunk | Producer -> last GPU reader (code-visible) |
|---|---|---:|---|
| `selectedExperts` | `routes*4` | 81,920 / 81,920 / 32,768 | router/select -> route grouping |
| `routingWeights` | `routes*4` | 81,920 / 81,920 / 32,768 | router/select -> combine |
| `tileDescriptors` | `tiles*12` | 16,384 / 16,384 / 16,384 | route grouping -> expert passes/gather/combine-resident |
| `tileCount` | `28` | 16,384 / 16,384 / 16,384 | route grouping -> indirect expert dispatch / combine-resident |
| `groupedRoutes` | `groupedRows*4` | 163,840 / 163,840 / 98,304 | route grouping -> gather |
| `routeRows` | `routes*4` | 81,920 / 81,920 / 32,768 | route grouping -> combine |
| `groupedInput` | `groupedRows*2560*2` | 199,229,440 / 199,229,440 / 122,880,000 | router score staging then gather -> gate/up; listed input is reused by subsequent expert passes |
| `expertIntermediate` | `groupedRows*640*2` | 49,807,360 / 49,807,360 / 30,720,000 | gate/up -> down |
| `expertOutput` | `groupedRows*2560*2` | 199,229,440 / 199,229,440 / 122,880,000 | gate/down outputs -> combine |
| `groupedSums` | `0` staged path | 0 / 0 / 0 | unused on staged listed path |

Values/formula audit: one shared slice gives `tiles=1216,1216,750`; `groupedRows=38,912,38,912,24,000`. For the 2048 example, `routes=2048*10=20,480`; `tiles=floor(20,480/32)+512+ceil(2048/32)=640+512+64=1,216`; `groupedRows=1,216*32=38,912`; input bytes `38,912*2,560*2=199,229,440` (12,160 pages exactly). For the 692 example, `routes=6,920`; `tiles=floor(6,920/32)+512+ceil(692/32)=216+512+22=750`; `groupedRows=24,000`; input bytes `24,000*2,560*2=122,880,000` (7,500 pages exactly). These formula values are `DERIVED`; their shape assumptions are stated above.

Current arena sharing matters. `prefillGroupTensor` marks selected experts, routing weights, tile descriptors/count, grouped routes, route rows, and expert output as per-chunk group tensors (`RuntimeArenas.hpp:280-308`). The other scratch fields (`groupedInput`, `expertIntermediate`, `groupedSums`) are shared at the maximum chunk size. Thus current **per-chunk execution with reused shared scratch** costs the sum of page-rounded per-chunk fields for those seven per-chunk fields, plus one maximum-chunk copy of the other three: `DERIVED 522,452,992 + 199,229,440 + 49,807,360 = 771,489,792 bytes` (about `DERIVED 735.6 MiB`, using 1 MiB=1,048,576 bytes). This calculation treats every field's recorded workspace capacity as allocated/live in the prefill arena; fields are not all simultaneously used by the same kernel, but the arena reserves the whole tensor set.

For one merged group, the same code-sized bound is `tiles=floor(47,880/32)+512+ceil(4,788/32)=1,496+512+150=2,158`; `groupedRows=2,158*32=69,056` (`2,000*32=64,000`; `158*32=5,056`; total `69,056`). Page-rounded merged scratch is:

- selected experts `ceil(191,520/16,384)*16,384 = 196,608` bytes;
- routing weights `196,608` bytes;
- descriptors `ceil(2,158*12/16,384)*16,384 = 32,768` bytes;
- tile count `16,384` bytes;
- grouped routes `ceil(69,056*4/16,384)*16,384 = 278,528` bytes;
- route rows `196,608` bytes;
- grouped input `69,056*2,560*2 = 353,566,720` bytes;
- expert intermediate `69,056*640*2 = 88,391,680` bytes;
- expert output `353,566,720` bytes;
- grouped sums `0` bytes on the staged path.

`DERIVED`: merged total = **796,442,624 bytes**. Against current MoE scratch reserve **771,489,792 bytes**, that is `796,442,624-771,489,792 = 24,952,832 bytes` (about `23.8 MiB`) more. **Verdict: DOES NOT FIT** within the current MoE scratch allocation under the source-sized worst-case bound and no proven alias/reuse. This is a reserve comparison, not total process peak RSS. The decisive assumption is that group-level input/intermediate storage must hold all grouped rows simultaneously and cannot alias the existing maximum-chunk shared input/intermediate while those rows remain live. If P0 establishes a smaller *actual allocated* group tile map, or proves a dead-range alias/replacement elsewhere in the existing prefill arena, recalculate; current historical evidence does not prove either. Exact full-arena spare capacity cannot be computed from these files without the exact model/operator geometry and full P0 runtime configuration.

## F. Open questions and P0 confirmations

1. Confirm provenance and exact frozen prompt length/cache state, then record `Runtime::preparePrefill`'s actual chunk vector for P0. The historical vector is `[2048,2048,692]` for 4788 tokens; P2 spec states 4713 P0 tokens, whose final remainder would be `4713-4096=617` only if the P0 chunk size is still 2048 (`DERIVED conditional`, not confirmed route evidence).
2. Supply committed per-expert route histograms per chunk from the same P0 baseline process. T9's actual-paste 2048-row histogram is explicitly unknown; uniform Monte Carlo cannot stand in for it.
3. Confirm P0's exact MoE `MoeShape`, especially shared slice count, runtime `tileRows`, staged kernel/config selection, and whether T11's tail path is the active build. This ledger used historical T9 shape plus one shared slice as a `GUESS` for memory sizing.
4. Recompute exact post-T11 descriptor tiles, executed padded rows, listed items/pairs, and page-rounded scratch with the actual P0 route vector. Historical CSV supplies only aggregate Monte Carlo rows/items, not exact chunk/expert data.
5. Determine exact arena bytes and actual peak footprint for the P0 geometry/operator plans. The source defines how to calculate them, but historical inputs here do not include enough model geometry or operator-plan values for an exact whole-arena budget/spare-capacity verdict.
6. Resolve whether candidate buffers can safely alias/reuse existing dead scratch ranges while asynchronous consumers are complete. No such group-level lifetime proof is committed; the no-alias source-sized comparison above is a no-go.
7. P0 must confirm if the untracked trace/preflight files are genuine products of its fresh run, and commit/freeze them before their values are promoted from `UNVERIFIED`.
8. No historical per-route cross-chunk bitwise proof or merged-vs-chunked GPU timing exists: T9/T10b record the study as unverified/not run through a successful first pipeline compile (`implementation_notes.md:322-330,864-875`). Do not claim exactness or a GPU speed result from this ledger.

## G. Sources read

Repository/spec sources (line ranges used):

- `spec/prefill-800-implementation/spec.md:44-50` — Amendment 1 context only.
- `spec/prefill-800-implementation/p2-r9b/spec.md:1-41`; `plan.md:1-44`; `tasks.md:1-5` — intended P2 inputs, restrictions, questions.
- `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:246-344` — T9 probe, model assumptions, simulation, limitations.
- `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:829-881` — T10 rejected patch, T11 tail step, T10b grouping design and status.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t9/padding_sim.csv:1-6` — aggregate uniform-routing simulation values.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t9/padding_sim.py:1-55` — simulation assumptions and item/padding algorithm; read only, not executed.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t9/decomp.log:1-80` — probe route/tile/padding observations for synthetic 2048/603 row inputs; not prompt routes.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t9/study.log:1-3`, `v5-compare-2048.log:1-5`, `variants1.log:1-48` — timeout, same-process comparison, and variants capture.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t10/t10-rejected.stat:1-16` — rejected patch file list/stat.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t10/t11-tail8-from-chunk-wt.patch` — T11 kernel patch (whole patch read; no line-numbered log).
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t10/ident-run.log:1-2` — T10 identity capture.
- `spec/ideas-25tps/58-prefill-800-exact/evidence/t11/cmp603-run.log:1-6`, `sab603-v2-run.log:1-3`, `ident-run3.log:1-2`, `abab5-run.log:1-19`, `micro/run1.log:1`, `micro/run2.log:1-2`, `micro/run3.log:1-2`, `micro/run4.log:1-2`, `micro/run5.log:1-2` — T11 gate/sabotage/model/microbench evidence; detailed results summarized in implementation notes above. The ABAB and micro captures were not used to derive this ledger's timings.

Read-only source checkout (HEAD verified as the supplied 681fb7b commit; line ranges used):

- `~/.kaplumba/dev/wt-58-int/runtime/model/Runtime.cpp:2188-2273` — greedy chunk construction and vector semantics.
- `.../runtime/model/Model.hpp:584-598` — 2048-row prefill budget.
- `.../runtime/model/RuntimeArenas.hpp:59-95,165-185,280-308,311-340,380-402` — configured chunk rows, group tensors, arena allocation/views.
- `.../runtime/model/RuntimeArenas.cpp:9-24,140-171` — prefill tensor sizing and total arena byte calculation.
- `.../runtime/ops/MoE.hpp:27-99,173-245,272-282` — route shape/default shared slice, tile bound, scratch fields and tile family.
- `.../runtime/ops/MoE.cpp:68-90,442-485,487-507,610-635` — workspace formulas, routing, gather/pass/combine ordering.
- `.../runtime/ops/Linear.hpp:160-175`; `.../runtime/ops/Linear.cpp:101-105` — Table16 byte/sum formulas; sums are zero for staged path.
- `.../runtime/metal/abi/MoE.h:30-47,137-148,150-153` — descriptor, tile count, listed item layout.
- `.../runtime/metal/kernels/shared/moe_gguf.metal:503-529,534-645` — T11 tail rounding and listed gate/up/down readers.
- `.../runtime/model/ExpertStore.cpp:295-302,4113-4189` — 16 KiB page constant and per-part subset execution.

Unverified local artifacts noted but not used as historical evidence: `evidence/p2-r9b/route-trace.jsonl`, `request-preflight.txt`, and `trace-run/{request.json,result.json,prompt.txt,server.log}`. They are untracked; provenance unknown.
