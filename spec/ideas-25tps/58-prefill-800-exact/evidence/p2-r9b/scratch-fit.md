# P2.2 scratch-fit analysis (historical inputs; recheck vs P0)

P2.2 requires proving that peak memory is not raised; comparing with the existing scratch reserve is an approximation of that requirement. The reserve is an arena scratch number, not total process `phys_footprint`; proving total process footprint requires a model run, which is out of scope here.

## Inputs (with file:line)

- Source checkout HEAD verified as `681fb7b35eef426cbb45bd4c6ccce73c06809454` (`git rev-parse HEAD`); files are read-only.
- `route-ledger.md:90-105`: current reserve is `771,489,792 B`; all-group merge is `796,442,624 B`, `24,952,832 B` over. Historical shape: H=2,560, I=640, 512 experts, top-k=10, one shared slice is a stated `GUESS`; do not promote historical inputs to P0 facts (`route-ledger.md:66-73,107-115`).
- Historical chunk vector `[2,048, 2,048, 692]` is `DERIVED` from the T9/T11 historical 4,788 rows and 2,048-row chunks, not the frozen P0 vector (`route-ledger.md:20-29`).
- P2.2 requires no higher peak (`spec/prefill-800-implementation/tasks.md:32`). P0 must recheck chunk vector, shape, routes, actual arena geometry and footprint (`route-ledger.md:107-115`).
- Page rounding uses 16,384-byte pages as a conservative assumption (`route-ledger.md:69,71`). Formula for each nonzero field: `ceil(raw_bytes / 16,384) * 16,384` (`DERIVED(formula)`).
- Fields/order/formulas are from `route-ledger.md:68-88`; cross-chunk current tensor ownership is from `RuntimeArenas.hpp:280-308,321-342` and `RuntimeArenas.cpp:140-164`.

## Reserve baseline (771,489,792 B) recomputed (DERIVED)

Current design reserves seven group tensors per chunk, plus one shared maximum-chunk grouped-input, intermediate and sums area (`RuntimeArenas.hpp:299-308`; `RuntimeArenas.cpp:147-164`). Using the ledger's page-rounded field subtotals:

| Component | Bytes |
|---|---:|
| Seven per-chunk group fields, summed across three chunks | `522,452,992` — `DERIVED(ledger per-field sums)` |
| Shared grouped input at 2,048 rows | `199,229,440` — `DERIVED(38,912 * 2,560 * 2, page-rounded)` |
| Shared intermediate at 2,048 rows | `49,807,360` — `DERIVED(38,912 * 640 * 2, page-rounded)` |
| Total reserve | `771,489,792` — `DERIVED(522,452,992 + 199,229,440 + 49,807,360)` |

## Candidate C1 — all rows merged, try aliasing input/output to chunk storage

**(a) Bytes.** Merged bound is all listed storage live at once; proposed alias does not reduce the merged input/output capacity requirement.

| Field | Page-rounded bytes |
|---|---:|
| selectedExperts | `196,608` — `DERIVED(ceil(191,520/16,384)*16,384)` |
| routingWeights | `196,608` — `DERIVED(ceil(191,520/16,384)*16,384)` |
| tileDescriptors | `32,768` — `DERIVED(ceil(2,158*12/16,384)*16,384)` |
| tileCount | `16,384` — `DERIVED(ceil(28/16,384)*16,384)` |
| groupedRoutes | `278,528` — `DERIVED(ceil(69,056*4/16,384)*16,384)` |
| routeRows | `196,608` — `DERIVED(ceil(191,520*4/16,384)*16,384)` |
| groupedInput | `353,566,720` — `DERIVED(69,056*2,560*2)` |
| expertIntermediate | `88,391,680` — `DERIVED(69,056*640*2)` |
| expertOutput | `353,566,720` — `DERIVED(69,056*2,560*2)` |
| groupedSums | `0` — `MEASURED(route-ledger.md:71,86; staged path)` |
| **Total / reserve / over** | **`796,442,624 / 771,489,792 / 24,952,832 B`** — `DERIVED(sum fields; total-reserve)` |

**(b) Live-range proof.** `addRouting` writes route selections/group metadata (`MoE.cpp:442-485`). Gather writes groupedInput, then listed gate/up reads groupedInput and writes expertIntermediate; down reads expertIntermediate and writes expertOutput; combine reads expertOutput/routes/weights (`MoE.cpp:610-634`; `MoE.cpp:132-134,160-226,260-281`; `moe_gguf.metal:532-570,572-645`). Runtime allocates the seven group fields as distinct per-chunk views; non-group fields are one shared view (`RuntimeArenas.hpp:299-342`; `RuntimeArenas.cpp:147-164`). `Runtime.cpp:2188-2273` constructs chunk slots in order and retains chunk-local row/state boundaries. Expert-major execution retains every chunk's outputs until combine across subsets (`RuntimeArenas.hpp:302-304`; `ExpertStore.cpp:4113-4189`). Thus output cannot alias a chunk input/output while outputs are outstanding; groupedInput cannot alias expertOutput because groupedInput is reused across subsets while prior subset outputs remain for combine (`MoE.cpp:614-626,629-634`). Graph dispatches are ordered, and host steps run after preceding dispatch completion (`CommandGraph.hpp:18-22,66-88`); this orders reuse but does not end the overlapping output lifetime. **(d) DOES NOT FIT**; no safe alias established, over by `24,952,832 B` (`DERIVED(796,442,624-771,489,792)`).

**(c) Kept time.** All-group merge is the full simulated `-0.43 s` remaining estimate: `1.00` fraction (`DERIVED(-0.43/-0.43)`); uniform-routing simulation, not measured (`route-ledger.md:90-105`).

## Candidate C2 — merge historical chunks two and three; retain chunk one

**(a) Bytes.** First chunk retains its fields; merged 2,740-row group replaces the other two chunks' fields. The grouped input/intermediate shared view is sized for the merged group.

| Field | Total bytes |
|---|---:|
| selectedExperts | `196,608` — `DERIVED(81,920 + ceil(27,400*4/16,384)*16,384)` |
| routingWeights | `196,608` — `DERIVED(81,920 + ceil(27,400*4/16,384)*16,384)` |
| tileDescriptors | `49,152` — `DERIVED(16,384 + ceil(1,454*12/16,384)*16,384)` |
| tileCount | `32,768` — `DERIVED(2*16,384)` |
| groupedRoutes | `360,448` — `DERIVED(163,840 + ceil(46,528*4/16,384)*16,384)` |
| routeRows | `196,608` — `DERIVED(81,920 + ceil(27,400*4/16,384)*16,384)` |
| groupedInput | `238,223,360` — `DERIVED(46,528*2,560*2)` |
| expertIntermediate | `59,555,840` — `DERIVED(46,528*640*2)` |
| expertOutput | `437,452,800` — `DERIVED(199,229,440 + 46,528*2,560*2)` |
| groupedSums | `0` — `MEASURED(route-ledger.md:71,86; staged path)` |
| **Total / reserve / margin** | **`736,264,192 / 771,489,792 / 35,225,600 B`** — `DERIVED(sum fields; reserve-total)` |

**(b) Live-range proof.** The exact same producer/readers apply as C1 (`MoE.cpp:442-485,610-634`; `moe_gguf.metal:532-570,572-645`). Separate output storage remains for chunk one and the merged group because the combine waits on each output; other group fields are separate for those two work units (`RuntimeArenas.hpp:299-308,321-342`). Replacing the chunk-two and chunk-three field reservations with one merged reservation and resizing shared input/intermediate to merged rows is within the field sum above (`RuntimeArenas.cpp:140-164`). This does not alias live outputs. Chunk construction and cache/state boundaries remain as authored (`Runtime.cpp:2188-2273`; `Model.hpp:584-598`). `ExpertStore` already sequences subset dispatches for all parts, with the shared input/intermediate explicitly reused and only expertOutput retained (`ExpertStore.cpp:4113-4189`; `MoE.cpp:614-626`). Dispatch/host ordering is documented by `CommandGraph.hpp:18-22,66-88`. A new cross-chunk source selector is unimplemented, so this proves a capacity layout, not runtime exactness. **(d) FITS** the scratch reserve by `35,225,600 B` (`DERIVED(771,489,792-736,264,192)`), conditional on P0 sizes and the proposed source-selector implementation.

**(c) Kept time.** T9-style simulation: 20 independent uniform top-10 routes across 512 experts per draw; executed rows use the T11 8-row tail rule; padding is executed minus live. A CPU-only independent-RNG rerun estimated the two-three merge at 3,590 padding rows; use the committed aggregate T11 baseline and all-merged values of 5,365 and 1,818 (`route-ledger.md:78-88`). Fraction `((5,365-3,590)/(5,365-1,818)) = 0.500`; retained estimate `-0.43*0.500 = -0.215 s` (`DERIVED(simulation; ratios rounded)`). Uniform-routing simulation, not measured; rerun uses independent RNG and is approximate, not the committed CSV's exact draws.

## Candidate C3 — two contiguous 2,394-row halves, shared input/intermediate reused

**(a) Bytes.** Each half has its own route metadata and output, while groupedInput/intermediate use one shared area sized to the larger half. This splits the historical rows into contiguous halves; one boundary falls inside an original chunk.

| Field | Total bytes |
|---|---:|
| selectedExperts | `196,608` — `DERIVED(2*ceil(23,940*4/16,384)*16,384)` |
| routingWeights | `196,608` — same formula as selectedExperts |
| tileDescriptors | `32,768` — `DERIVED(2*ceil(1,335*12/16,384)*16,384)` |
| tileCount | `32,768` — `DERIVED(2*16,384)` |
| groupedRoutes | `360,448` — `DERIVED(2*ceil(42,720*4/16,384)*16,384)` |
| routeRows | `196,608` — same formula as selectedExperts |
| groupedInput | `218,726,400` — `DERIVED(42,720*2,560*2)` |
| expertIntermediate | `54,689,792` — `DERIVED(ceil(42,720*640*2/16,384)*16,384)` |
| expertOutput | `437,452,800` — `DERIVED(2*42,720*2,560*2)` |
| groupedSums | `0` — `MEASURED(route-ledger.md:71,86; staged path)` |
| **Total / reserve / margin** | **`711,884,800 / 771,489,792 / 59,604,992 B`** — `DERIVED(sum fields; reserve-total)` |

**(b) Live-range proof.** Each half has separate route metadata and expertOutput through its combine (`MoE.cpp:442-485,629-634`; `moe_gguf.metal:532-570,572-645`); therefore outputs do not alias. GroupedInput and expertIntermediate may share one allocation across halves: gather writes groupedInput, gate/up reads it and writes intermediate, down reads intermediate; after down completes, those two fields are dead for that half (`MoE.cpp:614-626`; `MoE.cpp:132-134,160-226,260-281`; `moe_gguf.metal:532-570,610-645`). Existing expert-major subset execution already reuses those same shared fields serially and retains only expertOutput (`MoE.cpp:614-626`; `ExpertStore.cpp:4113-4189`). CommandGraph's dispatch list and host steps place later work after earlier GPU completion (`CommandGraph.hpp:18-22,66-88`), supplying the required overwrite ordering. Contiguous halves keep each token's routes together and can combine tokens in half order; implementation must map each half to its original chunk rows without changing chunk state/cache commits (`Runtime.cpp:2188-2273`; `Model.hpp:584-598`). This is a valid replacement capacity plan, but source-selector and per-token identity are not yet implemented or tested. **(d) FITS** by `59,604,992 B` (`DERIVED(771,489,792-711,884,800)`), conditional on preserving the documented sequential ordering and P0 dimensions.

**(c) Kept time.** Same T9-style uniform-routing simulation, with independent uniform draws for each contiguous half, gives about 3,598 padding rows. Applying the committed T11 aggregate endpoints: `((5,365-3,598)/(5,365-1,818)) = 0.498`; retained estimate `-0.43*0.498 = -0.214 s` (`DERIVED(simulation; ratios rounded)`). Uniform-routing simulation, not measured; exact prompt routes may differ.

## Verdict summary

- C1: `796,442,624 B` vs `771,489,792 B`; DOES NOT FIT by `24,952,832 B`; keeps `1.00` of simulated `-0.43 s` (`DERIVED`); no proven dead output range.
- C2: `736,264,192 B` vs `771,489,792 B`; FITS by `35,225,600 B`; keeps `0.500` / about `-0.215 s` (`DERIVED(simulation)`); conditional on P0/source-selector validation.
- C3: `711,884,800 B` vs `771,489,792 B`; FITS by `59,604,992 B`; keeps `0.498` / about `-0.214 s` (`DERIVED(simulation)`); conditional on P0/source-selector validation.
- Recommendation: C3 is the smallest modeled reserve use with nearly the same simulated saving as C2; treat as a capacity candidate only pending P0 recheck and exact source-selector proof. Neither fraction is a GPU measurement.

## Open questions for P0 (short)

- Confirm the frozen P0 chunk vector, MoE dimensions/shared slices, actual arena field sizes and per-expert route counts.
- Verify the two-half or partial-merge source selector, route identity, combine order and per-chunk GDN/KV/cache results; compare per-route outputs bitwise.
- Measure total process `phys_footprint` only after authorized model testing; the arena reserve comparison cannot establish it.
