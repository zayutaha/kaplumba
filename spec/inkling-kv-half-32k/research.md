# Inkling-2-Mini 32k Active KV Research (`spec/inkling-kv-half-32k`, T3 / Job B)

> **Worktree:** `/Users/zayaantaha/.kaplumba/work/kvhalf-b` (HEAD `3becb28`, source untouched)  
> **Scope:** Requirements **R2**, **R3**, **R5** under `spec/inkling-kv-half-32k/spec.md` (bit-exact BF16 output, no quantization/rounding, no shorter window or max context, no shifting KV into another RAM bucket, no speed or branch-back regression).  
> **Status tags used below:** **[Source]** = directly verified formula/constant in runtime code; **[Measured]** = recorded in prior or T1 benchmark artifacts (cited); **[Derived/Projected]** = computed from [Source] geometry and [Measured] rates.

---

## Executive Summary

1. **R2 Reconciliation (100% byte-exact):**
   - `KvPool::formSnapshot` (`runtime/engine/KvPool.cpp:379-390`) reports `active_bytes` at **whole-extent** granularity (`activeExtents * extentPages * bytesPerPage(form)`), not occupied page payload.
   - Under Studio's launch (`--max-concurrent-requests 2 --kv-format bf16 --max-context 65536 --max-cache-disk 4G --expert-memory 8G --max-memory 17G`), `Layout::extentPagesFor` picks **`extentPages = 18`** (`108 MiB` Full extent, `18 MiB` Slim extent).
   - **Prior 32k baseline (`decode-samples.json`, `prompt=32,768, gen=24`, `1,026 = 99 Full + 927 Slim`):**  
     `ceil(99/18) * 108 MiB + ceil(927/18) * 18 MiB = 648 + 936 = 1,584 MiB (1,660,944,384 B)` active (+ `126 MiB` empty runways = `1,793,064,960 B` allocated). Occupied breakdown: **`1,026 MiB` global K/V (64.8%)**, **`160 MiB` in-window local K/V**, **`10 MiB` open+speculative local K/V**, **`325 MiB` (`65` pages) already-passed Full local K/V** (`64` durable pinned by prior turn states at `4,096`/`8,160` + `1` passed tail page), and **`63 MiB` intra-extent slack**.
   - **Today's T1 Studio cold baseline (`t1-baseline.out`, `base2` `prompt=32,468`, `1,021 = 39 Full + 982 Slim`):**  
     `3 * 108 + 55 * 18 = 324 + 990 = 1,314 MiB (1,377,828,864 B)` active (+ `18 MiB` empty Slim runway = `1,396,703,232 B` allocated). Occupied breakdown: **`1,021 MiB` global K/V (77.7%)**, **`160 MiB` in-window local K/V**, **`10 MiB` open+speculative local K/V**, **`25 MiB` (`5` pages, `4` when `full=38`) passed Full local K/V** pinned by `active.replayPoint` at `32,448`, and **`98–104 MiB` intra-extent slack** (`15–16` free Full slots × 6 MiB + `8` free Slim slots × 1 MiB).
   - **Second-lane reservation inside `KvPool`:** **`0 B`**. Idle lanes have no reserved KV partition; `ExecutionLimits::runwayPages` (`max(lanes, 4)`) gives the same 64-page startup runway floor for `lanes=1..4`. Outside `KvPool`, `DFlashDraftRing` (`40.00 MiB`/active lane BF16 KV) and `DFlashContextWindow` (`2.53 MiB`/lane + per cached state) live in `stateAllocatedBytes` (`48,431,104 B` / active lane), and 2nd-lane `DecodeArena` buffers live in `shared_decode_bytes`.
2. **R3 Feasibility Verdict (50% Target Unreachable):**
   - **No exact combination reaches `<= 50%`** (`<= 792 MiB` vs `1,584 MiB`, or `<= 657 MiB` vs `1,314 MiB`) under the spec restrictions.
   - Inkling-2-Mini has **8 dense global attention layer applications** (`5, 11, 17, 23, 29, 35, 41, 47`), **8 KV heads** (24 Q heads, 3:1 GQA), **128 dim**, BF16, with **zero algebraic K=V, pass-reuse, GQA-expansion, or staging/pool duplication**.
   - At 32k (`1,021–1,026` pages), raw global K/V alone is **`1,021–1,026 MiB`**, plus **`165–170 MiB`** un-evictable in-window/open/speculative local K/V -> **`1,191–1,196 MiB` raw payload floor** (`75.5%` of `1,584 MiB`; `91.0%` of `1,314 MiB`).
   - Best measured GPU lossless BF16 tile compression (`tile_probe.mm` variable-width: `-21.27%`) still leaves **`~808 MiB` compressed global + `165–170 MiB` local = `~942–978 MiB`** (fails `792 MiB` by `150+ MiB`), while slowing tile dot products by **`2.07×–2.21×`** (`+10–11 ms` / cycle on `~9.16 ms` projected global attention at 32k -> **`-14% to -22%` decode tok/s regression**). SSD streaming of dense global KV (`512–1,024 MiB/cycle` against `4.25–5.5 GB/s` SSD ceiling already shared with `183–187 MiB/cycle` MoE expert reads) adds **`~98–336 ms/cycle`** against a `40–68 ms` cycle (**`2.4×–8×` slower**).
   - **Best reachable lossless exact figures (zero speed regression):**
     - Multi-turn 32k (`decode-samples.json` workload, `64+` durable passed Full pages): **`~1,208–1,224 MiB`** (`-22.7% to -23.7%`, saving `360–376 MiB` via Candidate A + smaller Full extents).
     - Cold 1-turn 32k (`t1-baseline` `base2`, `1,314 MiB`): **`~1,224 MiB`** (`-90 MiB`, `-6.8%`) from finer extents alone, or **`~1,204–1,206 MiB`** (`-108 to -110 MiB`, `-8.2% to -8.4%`) if replay-tail write-behind enables Candidate A trimming during `r1`.
3. **R5 Top-2 Ranked Designs (by bytes saved per risk):**
   - **Rank #1:** **Candidate A (2-Lane-Safe Disk-Backed Passed Full Pages + Safe Replay-Tail Persist Option)** — saves `0–108 MiB` (cold) / **`360 MiB`** (multi-turn) active KV at `0%` steady decode tok/s cost. Uses private-page full restore (`192 MiB`) when another lane holds the shared `Slim` prefix page to eliminate the prototype's `lanes=1` restriction cleanly.
   - **Rank #2:** **Candidate B (Fine-Grained Extents for Hybrid Slimmable Layouts + Empty Runway Trim)** — reduces `extentPages` from `18`/`25` to `4` or `6` (`24–36 MiB` Full / `4–6 MiB` Slim) with zero Metal kernel/ABI changes (`extentAlignmentPages() == 1`), saving **`~80–90 MiB` active** on cold 32k (`~42–56 MiB` on `1,584 MiB`), eliminating the `+143 MiB` `lanes=1` (`extent=25`) anomaly, shrinking empty runways by `~86–143 MiB` `allocated_bytes`, and unlocking linear page-level payoffs for Candidate A.

---

## R2: Exact 32k Active KV Byte Budget & Reconciliation

### 1. Model & KV Page Geometry `[Source]`
Verified from `runtime/model/Inkling2Loop.hpp` (`:303-368`, `:470-486`), `runtime/model/Inkling2LoopGguf.cpp` (`:175-223`), `runtime/model/ModelDescriptor.mm` (`:907-936`), and `runtime/ops/PagedKv.hpp` (`:101-266`):

| Parameter | Value | Source |
|---|---:|---|
| Physical weight layers / Unrolled applications | `24` weight layers -> **`48` attention applications** (`[0..5]`, `[6..17] × 3`, `[18..23]`) | `Inkling2Loop.hpp:303-309, 351, 470` |
| Attention families (`slidingWeightLayers = 0x7DF7DF`) | Weight layers `5, 11, 17, 23` are global -> **`8` global apps** (`5, 11, 17, 23, 29, 35, 41, 47`) + **`40` sliding apps** (`slidingApplications = 0x7DF7DF7DF7DFull`) | `Inkling2Loop.hpp:309, 477, 484-485` |
| Heads, head dim, format | `24` Q heads, **`8` KV heads** (GQA 3:1), **`128` head dim**, **BF16** (`2 B/elem`, `0` scale bytes), no RoPE, GDN layers `0` | `Inkling2Loop.hpp:359-368, 471`; `PagedKv.hpp:220-232` |
| Sliding window / Block page size | `windowTokens = 1023`, `kPageTokens = 32` -> **`windowPages = 32`** (covering 1,024 keys incl. row's own) | `PagedKv.hpp:101, 214-216`; `RelativeAttention.hpp:156` |
| Reads / Index / Slimmable | `Reads::EveryPage` (dense), `indexDimension = 0` (`indexBytes = 0`), `valuesTokenMajor = false` (K token-major, V dim-major), `slimmable = true`, `spillable = false` | `PagedKv.hpp:165-169, 257-266`; `ModelDescriptor.mm:907-908` |
| Bytes per 1 layer-page (`32` tok × `8` heads × `128` dim × `2 B` × `2` for K+V) | `131,072 B` (**`128 KiB`**) = `64 KiB` K + `64 KiB` V (**`4 KiB/tok/layer`**) | `PagedKv.hpp:220-236` |
| **`Full` model page (`48` layers)** | **`6,291,456 B` (`6 MiB`)** = **`192 KiB/token`** | `PagedKv.hpp:206, 248-250` |
| **`Slim` model page (`8` global layers)** | **`1,048,576 B` (`1 MiB`)** = **`32 KiB/token`** | `PagedKv.hpp:207, 248-250` |
| **Local-only portion (`40` sliding layers)** | **`5,242,880 B` (`5 MiB`)** = **`160 KiB/token`** | `Full - Slim` |

### 2. Extent & Runway Allocation Formulas for Studio Launch `[Source + Measured]`
Studio launch flags (`spec/inkling-kv-half-32k/implementation_notes.md:3`, `kvbench.py:109-112`, `restart-studio-backend.sh`):
`splash-1.7.3 serve-native --max-memory 17G --max-context 65536 --kv-format bf16 --verify-rows auto --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2`

- **Hard budget cap (`base2-1/server.log:2`, `base1-1/server.log:2`):** On this 24 GB Apple M4 Pro (`25,769,803,776 B`, 20 GPU cores), `EngineMemoryPolicy::hardBudgetBytes` (`MemoryPlan.hpp:207-218`) caps `--max-memory 17G` at Metal `recommendedMaxWorkingSetBytes - workingSetMarginBytes ≈ 16.8 GiB`.
- **Streamed experts (`base2-1/server.log:11`):** `8 GiB` expert store (`8,191 MiB` floor, `2,567 / 3,072` experts resident, `100%` floor share because sized). Because experts stream, `RuntimeGeometry::prefillChunks = kPrefillGroupChunks = 4` (`RuntimeArenas.hpp:51, 133-134`), making `commandPages = groupPages = 4 * 2048 / 32 = 256` (`RuntimeResources.mm:801-802, 1036`), and `kvWindowFloorPages = 32 + 256 + 1 = 289` (`MemoryPlan.cpp:188-193`).
- **Extent selection (`PagedKv.hpp:268-328`, `MemoryPlan.cpp:451-464`):**  
  - `extentAlignmentPages() = 1` (since `dataBytesPerLayerPage = 65,536 B = kExtentRegionAlignmentBytes`).  
  - `kAllocationExtentTargetBytes = 128 MiB` gives `minimumExtentPages = 11` (`66 MiB`) and `maximumExtentPages = 32` (`192 MiB`).  
  - `Layout::extentPagesFor(budgetPages)` picks `extent in [11..32]` minimizing `budgetPages % extent` (tie-breaker closest to `128 MiB`).  
  - **[Measured]** Under Studio `lanes = 2`, the slightly larger `shared_decode_bytes` (`decodeStorageRows(2) = 32` vs `decodeStorageRows(1) = 16`, `QwenTarget.hpp:96-101`) shifts `budgetPages` so `extentPagesFor` selects **`kvExtentPages = 18`** (`108 MiB` Full extent, `18 MiB` Slim extent — directly confirmed by `spec/inkling-kv-reuse-efficiency/implementation_notes.md:1` and `base2-1/server.log:28`: `"needs 108.0 MiB, 18 pages"`).  
  - **[Measured]** Under `lanes = 1`, `extentPagesFor` selects **`kvExtentPages = 25`** (`150 MiB` Full extent, `25 MiB` Slim extent — confirmed by `base1-1/server.log:27`: `"needs 150.0 MiB, 13 pages"`).
- **How `kv.active_bytes` and `kv.allocated_bytes` are computed (`KvPool.cpp:207-212, 379-390`, `Status.cpp:448-471`):**
  ```cpp
  activeBytes      = record.activeExtents    * extentPages_ * bytesPerPage(form);
  allocatedBytes   = record.allocatedExtents * extentPages_ * bytesPerPage(form);
  reclaimableBytes = record.reclaimableExtents.count * extentPages_ * bytesPerPage(form);
  ```
  Wait-free page growth reserves pages for `[0 .. workEnd - 1]` where in decode `workEnd = active.exactTokens.size() + targetVerifyRows (16)` (`Engine.cpp:1845-1847`). **Even 1 occupied page in a new extent bills the entire extent (`+108 MiB` Full or `+18 MiB` Slim) to `kv.active_bytes`.**

### 3. Why Passed Full Pages Stay Full in RAM `[Source + Measured]`
`Cache::trimWindows` (`Cache.cpp:2386-2447`) converts Full pages -> Slim (`-5 MiB/page`) between commands only when `KvCache::orders` sets `trimmable = !entry.windowPins` (`KvCache.cpp:1125`) and `windowsPassed(page, index)` is true (`Cache.cpp:2294-2303`, meaning every active request's `windowStart = published - 32` has passed `index`):
- Any cached `CompositeState` (in RAM or on disk, including `active.replayPoint` published at `promptReplayBoundary(active)` and `headBoundary`) calls `KvCache::countState` (`KvCache.cpp:364-396`), incrementing `entry.windowPins` on its **`32`-page tail** (`[blockIndex - 31 .. blockIndex]`).
- `Cache::publishCompositeState` / `stateTailFull` (`Cache.cpp:504-523`) and `KvCache::tailFull` (`KvCache.cpp:437-445`) require every page in that 32-page tail to remain `Full` in RAM (`or Full on disk only when kvBlock is evicted from RAM`), so `trimWindows` is forbidden from slimming those `32`-page tails even long after decode moves past them.
- In a **cold single-turn 32k request (`r1`)**, `active.replayPoint` is published as `InUse` at `promptReplayBoundary(32,468) = 32,448` (`1,014` blocks, page indices `[0..1013]`; `Engine.cpp:888-891, 1500`). Its 32-page tail **`[982..1013]` stays pinned Full**, leaving `[0..981]` = **exact `982` Slim pages** (`t1-baseline/base2-1/result.json:33`), while generation past `1014` leaves `4–5` pages `[982..986]` pinned past `windowStart`!
- In a **multi-turn conversation (`decode-samples.json`)**, prior turns left two additional states cached at **`4,096` (`[96..127]`)** and **`8,160` (`[223..254]`)** (`spec/inkling-active-kv-lossless/implementation_notes.md:14, 18`, `checkpoint-windows.json`), pinning **`64` additional passed Full pages (`320 MiB` local K/V)**, plus `1–3` passed tail pages at `32,736` (`991..993`)!

### 4. Complete Byte-for-Byte Decomposition & Reconciliation `[Source + Measured]`

| Component at 32k Decode | Prior 32k Multi-Turn (`decode-samples.json`, `prompt=32,768, gen=24`, `lanes=2, ext=18`) | Prior 32k (`gen=80`, `lanes=2, ext=18`) | T1 Studio Cold `base2` (`t1-baseline.out`, `prompt=32,468`, `rep 1 / rep 2`) | T1 Cold 1-Lane `base1` (`t1-baseline.out`, `prompt=32,468`, `rep 1`) |
|---|---:|---:|---:|---:|
| **Active logical pages (`Full + Slim`)** | `1,026` (`99 + 927`) | `1,027` (`100 + 927`) | `1,021` (`39 + 982`) / `1,020` (`38 + 982`) | `1,020` (`38 + 982`) |
| **Extent allocation (`Full × ext + Slim × ext`)** | `6 × 108 + 52 × 18` (`108 F + 936 S slots`) | `6 × 108 + 52 × 18` (`108 F + 936 S slots`) | `3 × 108 + 55 × 18` (`54 F + 990 S slots`) | `2 × 150 + 40 × 25` (`50 F + 1,000 S slots`) |
| **Reported `kv.active_bytes`** | **`1,584 MiB`** (`1,660,944,384 B`) | **`1,584 MiB`** (`1,660,944,384 B`) | **`1,314 MiB`** (`1,377,828,864 B`) | **`1,300 MiB`** (`1,363,148,800 B`) |
| **(a) Global-layer K/V payload** (`active_pages × 1 MiB`) | **`1,026 MiB`** (`1,075,838,976 B`, `64.8%`) | **`1,027 MiB`** (`1,076,887,552 B`, `64.8%`) | **`1,021 / 1,020 MiB`** (`77.7%`) | **`1,020 MiB`** (`78.5%`) |
| **(b) Local K/V in live window** (`32` published × `5 MiB`) | **`160 MiB`** (`167,772,160 B`, `10.1%`) | **`160 MiB`** (`167,772,160 B`, `10.1%`) | **`160 MiB`** (`12.2%`) | **`160 MiB`** (`12.3%`) |
| **(c) Local K/V open + speculative verify** (`2` pages × `5 MiB`) | **`10 MiB`** (`10,485,760 B`, `0.6%`) | **`10 MiB`** (`10,485,760 B`, `0.6%`) | **`10 MiB`** (`0.8%`) | **`10 MiB`** (`0.8%`) |
| **(d) Local K/V of passed Full pages** (`× 5 MiB`) | **`325 MiB`** (`65` p: `64` durable + `1` tail; `20.5%`) | **`330 MiB`** (`66` p: `64` durable + `2` tail; `20.8%`) | **`25 MiB` (`5` p) / `20 MiB` (`4` p)** | **`20 MiB` (`4` p)** |
| **(e) Intra-extent slack** (`free F × 6 + free S × 1 MiB`) | **`63 MiB`** (`9 F + 9 S = 54 + 9`) | **`57 MiB`** (`8 F + 9 S = 48 + 9`) | **`98 MiB` (`15 F + 8 S`) / `104 MiB` (`16 F + 8 S`)** | **`90 MiB`** (`12 F + 18 S = 72 + 18`) |
| Sum `(a)+(b)+(c)+(d)+(e)` == `active_bytes` | **`1,584 MiB` (exact)** | **`1,584 MiB` (exact)** | **`1,314 MiB` (exact)** | **`1,300 MiB` (exact)** |
| **Empty / reclaimable extents (`allocated - active`)** | **`126 MiB`** (`1 Full 108 + 1 Slim 18`) | **`126 MiB`** (`1 Full 108 + 1 Slim 18`) | **`18 MiB`** (`0 Full + 1 Slim 18`; host claim stripped Full) | **`175 MiB`** (`1 Full 150 + 1 Slim 25`) |
| **Reported `kv.allocated_bytes`** | **`1,710 MiB`** (`1,793,064,960 B`) | **`1,710 MiB`** (`1,793,064,960 B`) | **`1,332 MiB`** (`1,396,703,232 B`) | **`1,475 MiB`** (`1,546,649,600 B`) |
| **Idle 2nd-lane KV reservation in `KvPool`** | **`0 B`** | **`0 B`** | **`0 B`** | **`0 B`** |

> *Reconciliation note on `normal-copy-decode.txt:4-5` vs `decode-samples.json`:* At `pages=1026`, `eligibility-trace.patch` (`disk-window-codex.patch:51-65`) walked `lane.cachedBlocks` (`<= 1,026`), counting `old=67` (`durable=64` from turns `4,096` + `8,160`, plus `3` newer passed pages pinned by `32,736` / replay state) leaving `99 - 67 = 32` live window Full pages + open/speculative page `1,026` (`100` Full total at `gen=80`). And in `t1-baseline/base2`, `base2-1/server.log:29,31` shows `host claim needs 756.0 MiB: met, took cache 756.0` right at prefill end (`ClaimClass::Host` sets `keepRunway = false`, `Cache.cpp:743`), explaining why `base2` retained `0` empty Full runway (`+18 MiB` Slim only -> `1,332 MiB` allocated) while `base1` retained both (`150 + 25 = 175 MiB` -> `1,475 MiB` allocated).

### 5. Any Other KV-Attributed Memory Outside `kv.active_bytes` `[Source + Measured]`
Per `MemoryAudit.hpp:29-55`, `StateLayout.hpp:108-156`, `DFlashDraft.hpp:22-70`, `DraftAttention.h:96-104`, `Inkling2Loop.hpp:245-247`, `Inkling2LoopSteps.cpp:61-95`, and `RuntimeArenas.cpp:203-408`:

1. **`DFlashDraftRing` (`states` account, NOT in `kv.*`):** `5` draft layers × `2` (K+V) × `8` KV heads × `2,048` sliding window × `128` dim × `2 B` BF16 = **`41,943,040 B` (`40.00 MiB`) per active lane** (`StateLayout.hpp:120-126`). Wait-free on-demand per lane: with 1 active request under `lanes=2`, only **1 ring (`40 MiB`)** is allocated; a concurrent 2nd request allocates `+40 MiB` (`+46.19 MiB` total lane state).
2. **`DFlashContextWindow` + Target Conv Aux State (`states` & `state_staging`):**
   - `DFlashContextWindow`: 4-bit codes + fp16 scale/min for `2,048` positions × `2,304` hidden = `2048 * 1152 + 2048 * 36 * 4 = 2,654,208 B` (**`2.53 MiB`**) per active lane AND per cached `CompositeState` resident in RAM (`DraftAttention.h:98-104`, `StateLayout.hpp:127-129`).
   - Target auxiliary short-conv state: `(4 - 1)` taps × `48` apps × `(2*1024 + 2*2304)` × `2 B` = **`1,916,928 B` (`1.83 MiB`)** per GDN cell (`2` cells per active lane + `1` cell per cached state; `Inkling2Loop.hpp:240-247, 484`).
   - Verified match to `status-restored.json:37` & `server.log:10`:  
     `laneStateBytes = 2 * 1,916,928 + 41,943,040 + 2,654,208 = 48,431,104 B (46.19 MiB)` (exact!).  
     `cachedBytes() = 1,916,928 + 2,654,208 = 4,571,136 B (4.36 MiB)` (exact `"states of 4 MiB"` and `state_staging_bytes`).
3. **Decode & Prefill KV Workspace/Tables (`shared_decode_bytes` & `shared_prefill_bytes`, fixed runtime):**
   - `DecodeArena`: `TargetArena` (`AttentionPartials`, `AttentionStatistics` for `lanes` × `32` splits × `24` fused rows) + `PageTable` (`lanes` × `32,768` entries × `8 B` = `256 KiB/lane`) + `Inkling2LoopSteps` verify scratch (`convolvedKeys`, `convolvedValues`, `keyValues`, `attentionCounters`). At `lanes=1`, `shared_decode_bytes = 47,038,464 B (44.86 MiB)` (`status-restored.json:39`); `lanes=2` scales `decodeStorageRows` (`16 -> 32`) + 2nd-lane workspace inside `shared_decode_bytes` (fixed account, outside `kv.*`).
   - `PrefillArena` (`1,149,845,504 B`, `status-restored.json:38`): shared scratch released `30 s` after idle (`ReleasableScratch`, `3becb28`), active during 32k prefill and short decodes right after prefill.
4. **Block-sparse KV spill readers (`KvBlockCache` + `KvHistoryStream`):** **`0 B`** (`spill.enabled == false`, `capabilities.sparseKv == std::nullopt`).

---

## R3: Feasibility Gate, Candidate Ceilings, Speed Costs & Global-KV Audit

### 1. Explicit Audit of Global-Layer K/V & Architectural Non-Redundancy `[Source]`

1. **Global layer count, heads, and dimensions:**
   - Exactly **8 global (full-attention) layer applications** out of 48 (`5, 11, 17, 23, 29, 35, 41, 47`; weight layers `5, 11, 17, 23` unrolled across `[0..5]`, `[6..17] × 3`, `[18..23]`; `Inkling2Loop.hpp:303-309, 470-486`).
   - **8 KV heads** per layer (`attentionKvHeads = 8`, 3:1 GQA vs `24` query heads), **128 head dimension**, **BF16** unquantized.
   - `8 layers × 2 (K+V) × 8 heads × 128 dim × 2 B = 32,768 B/token = 1,048,576 B (1 MiB) per 32-token Slim page`.
2. **Are K and V shared or redundant (`K = V`)?** **No (`0 B` removable):**
   - `Inkling2LoopGguf.cpp:195-201` loads completely independent projection matrices `attn_k.weight` and `attn_v.weight` (`[1024, 2304]`) and separate conv weights `attn_k_conv.weight` and `attn_v_conv.weight` (`[1024, 4]`).
   - Global layers additionally apply **separate input RMS norms** (`attn_k_inp_norm`, `attn_v_inp_norm`), separate block-residual queries (`mixerQueries = 3`), separate dynamic conv-tap projections (`attn_k_conv_proj`, `attn_v_conv_proj`), and separate loop message gates (`Inkling2Loop.hpp:490-571`, `Inkling2LoopTarget.cpp:205-249, 312-324`).
   - Even post-projection transforms differ: keys are L2-clipped (`22.6274`) and stored token-major (`[head][token][dim]`), whereas values are unweighted RMS-normalized and stored dim-major (`[head][dim][token]`) (`relative_attention_tile.h:681-707`, `KvExtent.h:56-70`). Measured `splash-codec.json` shows both K (`10,543,744 / 12,582,912 = 83.79%`) and V (`10,551,296 / 12,582,912 = 83.85%`) carry full entropy.
3. **Can loop passes (`[6..17] × 3`) share KV across passes?** **No (`0 B` removable):**
   - Each pass `0, 1, 2` reads a distinct block-residual stack and gated message inputs (`MessageGate`, `Inkling2LoopTarget.cpp:226-240`), producing distinct Q/K/V states; `Inkling2LoopSchedule::applications() == 48` and `requireLayers(48, 48)` (`Inkling2LoopTarget.cpp:52`) give each pass its own KV layer index.
4. **Are MQA/GQA heads duplicated per query group in pool or decode?** **No (`0 B` removable):**
   - `PageStorage` stores strictly **`8` KV heads** (`PagedKv.hpp:221`), not 24.
   - `relative_attention_bf16_decode*` (`relative_attention.metal:417-511`, `relative_attention_tile.h:435-509`) reads historical K and V **directly in-place from `page_table[page]`** into cooperative `matmul2d` slices with `group = 3` query heads sharing each `kv_head`. `layerRows.keys` / `values` (`RelativeAttention.cpp:357-361`) only hold the current decode step's `<= 32` convolved tokens, not history.
5. **Are there duplicate copies between `KvPool`, staging buffers, or `KvTier`?** **No (`0 B` removable):**
   - `BasicKvPageTier` (`KvPageTier.hpp:27-33`) streams `SlotFormat::transferSpans` directly out of `PageStorage` extent memory to `SlotFile` (`holds no memory of its own beyond what reads land in`), and Inkling has `KvBlockCache` = `0 B` and `KvHistoryStream` = `0 B`.

### 2. Per-Mechanism 32k Byte Ceilings & Grounded Speed-Cost Estimates

**Targets to beat (`50%` active KV at 32k decode):**
- vs prior `1,584 MiB` (`decode-samples.json`, `1,026` pages): **`<= 792 MiB`** (needs **`>= 792 MiB` saved**).
- vs T1 cold `1,314 MiB` (`t1-baseline.out` `base2`, `1,021` pages): **`<= 657 MiB`** (needs **`>= 657 MiB` saved**).

**Measured M4 Pro Decode Time Budget (`profile-8k.log`, `profile-16k.log`, `decode-profile-55`, `decode-cycle-diagnostic.jsonl`, `t1-baseline.out`):**
- Live Studio cycle wall time: `39.6–42.5 ms/cycle` (`decode-cycle-diagnostic.jsonl`, 2.2 tok/cyc -> ~55 tok/s) up to `~68 ms/cycle` (`t1-baseline.out` `base2` r1: 4.5 tok/cyc -> 65.9 tok/s). B1 diagnostic profiler (`profile-16k.log:48-69`): `52.21 ms` fused GPU (`54.42 ms` wall; `56.17 ms` across 1,498 separate dispatches).
- Global dense attention (`relative_attention_bf16_decode_scaled_table16`, 8 dispatches):
  - At 55 tokens: `0.238 ms` (`0.4%`, `decode-profile-55:85`).
  - At 8,189 tokens (`256 MiB` global KV read): **`2.755 ms`** (`5.2%`, `profile-8k.log:61`).
  - At 16,379 tokens (`512 MiB` global KV read): **`4.889 ms`** (`8.7%`, `profile-16k.log:57`).
  - **Measured bandwidth slope (`8k -> 16k`, `+256 MiB` -> `+2.134 ms`):** **`125.8 GB/s`** effective DRAM throughput. Extrapolating linearly to 32k (`1,024 MiB` global read): **`~9.16 ms` (`13.5%–22.9%` of a `40–68 ms` cycle; ~16.2% of a `56.5 ms` cycle)**.
- MoE expert streaming (`profile-16k.log:58, 106`): Expert store (`8,191 MiB`) already reads **`182.7–186.7 MiB/cycle` from SSD** (`4.1–4.3 ms` GPU `moe_expert_load`, ~7.3–8.2% cycle).

| Mechanism | 32k Byte Ceiling (Multi-Turn `1,584 MiB` / Cold `1,314 MiB`) | Savings at 32k | Grounded Speed-Cost Estimate & Gate Verdict |
|---|---|---:|---|
| **Raw Floor (no global reduction)** (`1,021–1,026` global + `32` window + `2` open/spec local) | `>= 1,191–1,196 MiB` payload (`~1,208–1,236 MiB` in `4–18`p extents) | — | Baseline decode speed; proves **shrinking local/slack alone cannot reach `792` or `657 MiB`**. |
| **Cand A:** Disk-backed passed Full pages (`KvCache` / `Cache`, 2-lane-safe + replay-tail persist) | `1,224 MiB` / `1,206 MiB` *(cold requires persisting `inUse` replay tail)* | **`360 MiB` (`-22.7%`)** multi-turn; **`0–108 MiB`** cold (`20–25 MiB` payload) | **0% steady decode tok/s impact** (pages stay `Slim` in RAM, global K/V untouched). Branch-back unspilling `32` local planes (`160–192 MiB`) adds **`~31–37 ms`** (`checkpoint-disk.json` median `31.30 ms` for `160 MiB` `pread`+CRC) on top of `~260–290 ms` `r3_ttft`. **PASSES decode gate.** |
| **Cand B:** Fine-grained extents (`extentPages` `18 -> 4–6`) + idle empty-runway trim | `1,528–1,542 MiB` / `1,224–1,236 MiB` (alone); **`1,208 MiB` / `1,204 MiB`** w/ A | **`42–90 MiB`** active slack (+`~86–143 MiB` empty runway `alloc`/`footprint`) | **0% steady decode impact**: BF16 `extentAlignmentPages()==1` preserves `64 KiB` kernel alignment (`PagedKv.hpp:274`). `+~200` extra `24–36 MiB` `MTLBuffer` allocs amortized over `59 s` prefill (`< 1 ms` total). **PASSES speed gate.** |
| **Cand C:** In-kernel lossless Metal BF16 tile codec (`tile_probe.mm` variable-width / fixed-4 on all global KV) | Variable (`-21.27%`): `808 MiB` global + `170 MiB` local = **`>= 978 MiB`** *(or `942 MiB` compressing local too)* | **`~218 MiB`** global (`~254 MiB` total payload) | **FAILS speed gate (`-14% to -22%` tok/s):** `tile_probe.mm` measured **`2.07×`** slower variable-width (`0.468 -> 0.968 ms`) & **`2.21×`** fixed-4 (`0.470 -> 1.039 ms`) dot product; applied to `~9.16 ms` 32k global attention adds **`+9.8–11.1 ms/cycle`** (and disrupts `matmul2d` HW slices in `relative_attention_tile.h:448-455` + variable slab offset). |
| **Cand C2:** CPU exponent-split LZFSE (`checkpoint_ram.cpp`, if ever used on cold RAM pages) | `-29.40%` on local (`70.60%` stored, `checkpoint-ram-lzfse.txt`); projected `>= 894 MiB` total | `~302 MiB` projected | **DISQUALIFIED (`~390 ms/cycle`):** `~61 ms` per `160 MiB` serial CPU decode -> `~390 ms` per `1 GiB` global per decode step (**`6×–10×` slower**). |
| **Cand D:** SSD streaming of dense global KV (`Reads::EveryPage`, moving `512–1,024 MiB` to disk) | Theoretical **`~170–680 MiB`** in RAM | `512–1,024 MiB` | **FAILS speed gate (`2.4×–8.4×` slower):** `splash-ssd-read-ceiling` ceilings on AP0512Z are `3.20–4.25 GB/s` (existing/small reads) to `5.5 GB/s` (clean >=2 MB QD2–4), shared with **`187 MiB/cycle`** expert streaming. Reading `1,024 MiB` takes **`195–336 ms/cycle`** (`512 MiB` takes `98–168 ms/cycle`) vs `40–68 ms` total cycle. Even pipelined behind `~47 ms` non-attention compute cannot hide `512+ MiB` without saturating SSD/MoE loads. |
| **Cand E:** `--max-concurrent-requests 1` (`base1` vs `base2`) / drop empty runways | `1,300` active / `1,475` alloc (`base1`) vs `1,314` / `1,332` (`base2`) | **`-143 MiB` worse alloc** on stock; `+14 MiB` active | Worse without extent fix because `lanes=1` picks `extent=25` vs `lanes=2` `extent=18`. |
| **Cand F:** Architectural removals (heads, `K=V`, loop passes, staging copies) | `0 B` | **`0 B`** | None exist under exactness (proven above). |

### 3. Does Any Exact Combination Reach 50%?
**No.**
- Every candidate preserving exact BF16 attention + full `1,024`-token sliding window + `<=` baseline decode tok/s leaves all `1,021–1,026 MiB` of global K/V in RAM (because global attention is dense across all history, SSD bandwidth is `> 3×` too slow to stream it per step, and the fastest measured Metal lossless BF16 unpacker runs **`2.07×` slower**, breaching the speed gate).
- **Even ignoring speed restrictions**, combining every lossless RAM mechanism measured so far (**Candidate A** + **`extentPages=4`** + **Metal `-21.27%` variable-width compression on every global & local page**) yields a theoretical payload+directory minimum of **`1,026 × 0.7873 + 34 × 5 × 0.7873 = 807.8 + 133.8 = ~942 MiB`** (`59.5%` of `1,584 MiB`; `71.7%` of `1,314 MiB`) — **still `150 MiB` (`285 MiB` vs T1) above 50%** while regressing decode throughput by ~15–22%.
- **Best reachable lossless exact configuration with zero decode speed regression (`Candidate A + Candidate B`):**
  - Multi-turn 32k (`decode-samples.json` shape, `34 Full + 992 Slim`): **`1,208 MiB`** at `ext=4` (`-376 MiB`, **`-23.7%`** vs `1,584 MiB`), or **`1,212 MiB`** at `ext=6`.
  - Cold 1-turn 32k (`t1-baseline` `base2`, `38–39 Full + 982 Slim`): **`1,224 MiB`** at `ext=4` without replay-tail disk write-behind (`-90 MiB`, **`-6.8%`** vs `1,314 MiB`), or **`1,204 MiB`** (`-110 MiB`, **`-8.4%`**) with replay-tail persistence.

---

## R5: Ranked Candidates & Top-2 Concrete Designs

### 1. Candidate Ranking by `(Bytes Saved at 32k) / Risk`

| Rank | Candidate | 32k Active KV Saved (Multi-Turn / Cold) | Speed / Exactness / Impl Risk | Score Verdict |
|---:|---|---:|---|---|
| **1** | **Cand A:** 2-Lane-Safe Disk-Backed Passed Full Pages (+ nonpersistent replay-tail persist) | **`360 MiB`** multi-turn / **`0–108 MiB`** cold | **Very Low:** `0%` decode tok/s impact; `~31–37 ms` disk restore on branch-back (`r3`); localized to `Cache`/`KvCache`/`WriteBehind`/`RuntimeResources`. | **Top Priority (Build & Ship)** |
| **2** | **Cand B:** Finer KV Extents for Hybrid Slimmable Layouts (`extentPages` `18/25 -> 4` or `6`) + Empty Runway Trim | **`~42–56 MiB`** multi-turn / **`~80–90 MiB`** cold (+ **`~86–143 MiB`** empty runways & `lanes=1` parity) | **Very Low:** `0` Metal kernel/ABI changes (`extentAlignmentPages()==1` preserves `64 KiB` alignment); localized layout/plan + extent/runway test updates; tiny `< 1 ms` prefill alloc cost across `59 s`. | **#2 High-ROI Synergistic Win** |
| **3** | **Cand C:** In-Kernel Metal Variable-Width BF16 Compression (`tile_probe.mm`) | `~218 MiB` theoretical payload | **Disqualifying High Risk:** **`2.07×` slower** dot-product -> `-14% to -22%` 32k decode tok/s regression; incompatible with HW `matmul2d`; still misses 50%. | **Reject** |
| **4** | **Cand D:** SSD Streaming of Global KV (`--max-cache-disk`) | up to `1,024 MiB` | **Disqualifying High Risk:** **`2.4×–8.4×` decode slowdown** (`~98–336 ms/cycle` I/O on shared AP0512Z SSD alongside `187 MiB/cycle` MoE loads). | **Reject** |
| **5** | **Cand F / E:** Architectural Removals / `--max-concurrent-requests 1` | `0 B` / `-143 MiB` worse alloc | Architectural removals impossible under bit-exactness; `lanes=1` alone hurts alloc due to `extent=25`. | **Reject** |

---

### 2. Design #1: Productionized 2-Lane-Safe Disk-Backed Passed Full Pages (Candidate A++)

> **Goal:** Remove the `SPLASH_TEST_DISK_BACKED_WINDOWS` / `lanes == 1` prototype limits in `spec/inkling-active-kv-lossless/disk-window-codex.patch`, enable safe concurrent 2-lane restore/promotion, strip debug `fprintf` overhead, and optionally allow async background disk copy of single-turn `inUse` `replayPoint` tails in temporary 4G disk mode so cold 32k decodes also shed their `4–5` pinned passed Full pages.

#### Exact Behavior & Concurrency Safety
1. **Trim eligibility (`runtime/engine/KvCache.cpp:437-445, 1122-1126`):**
   - Treat a pinned tail block (`entry.windowPins > 0`) as trimmable (`Full -> Slim`, `-5 MiB`) whenever `!pool_.pageActive(entry.page)` *(or already passed all active requests' `windowStart`, enforced by `Cache::windowsPassed`)* **and** `entry.slot && !entry.foreignCopy && entry.copyForm == kv::PageForm::Full && entry.transfer != Transfer::Draining`.
   - `KvCache::tailFull` (`:437-445`) accepts a `Slim` page on a block iff that exact durable `Full` disk copy is present and not `Draining` or `foreignCopy`.
2. **2-Lane-Safe Branch-Back / State Restore (`runtime/engine/Cache.cpp:2603-2679`):**
   - **Why `lanes=1` was needed in `disk-window-codex.patch:27, 117, 135`:** Mutating or restoring into a `Slim` page `page` shared with a live concurrent lane (`pool_.pageActive(page) == true`) would race with the other lane's in-flight Metal attention reads/writes on its 8 global layers (`PageStorage::releaseExtent`/copy invariant).
   - **Safe 2-lane fix (two cases in `Cache::restoreRequest`):**
     - **Case 1 (`!pool_.pageActive(page) && !kv_.held(block) && kv_.transfer(block) == KvCache::Transfer::None`):** No active concurrent lane holds `page` (and `Engine::allocate` calls `restoreRequest` between Metal commands, so `!backend_.commandInFlight()` holds for `PageStorage::copyPages`). Extending `Cache.cpp:2615`'s existing `unspilled` branch from `PageForm::Index` to tail `PageForm::Slim` pages lets `pool_.movePages(unspilled, PageForm::Full, ...)` atomically move the 8 global layers to `Full`, and `startRestore(block)` restores the tail page from disk (`kv_.slot(block)`).
     - **Case 2 (`pool_.pageActive(page) || kv_.held(block)` — concurrent lane actively holding the shared `Slim` page):** Allocate a **brand-new private `Full` page** via `admitPages(..., PageForm::Full, ...)`, record it in `active.privatePages` (`Cache.cpp:450, 2333`, which `Cache::passedKeptPages` and `Cache::checkInvariants` already support natively), leave `kv_.page(block)` and the shared `Slim` page untouched (Lane 1 keeps reading its `Slim` page safely), and restore **all 48 layers (`Full` payload = `6 MiB/page`, `192 MiB` for 32 pages -> `~37 ms` across 8 readers)** directly from `kv_.slot(block)` into that private `Full` page via `tier_->restore(kv_.slot(block), destPage, completion)` (safe because `SlotFile` already persists all `Full` regions in `kv_.slot(block)`).
3. **Unlocking Cold Single-Turn `r1` (`runtime/engine/WriteBehind.cpp:55-95` + `Engine.cpp:1499-1546`):**
   - Currently TWO gates block copying `active.replayPoint` (`32,448`) in Studio's nonpersistent 4G temp cache (`!cache_.persistent()`): `WriteBehind::inUse` (`:67-69`) skips `cache_.stateInUse(block)` completely, and `WriteBehind::run` (`:71-75`) only writes when `demanded(demandBytes)` sees unmet eviction demand (`Engine::copyDemandBytes()`). Thus `durable` stays `0` during cold `r1`.
   - Fix: Add an opt-in disk-window flag allowing `WriteBehind` to enqueue non-blocking background `Full` tail writes (`persist(block, false)` after `kDelayMilliseconds` or on window-trim eligibility, throttled behind `!claimWaiting` and disk quota `>= 200 MiB`, bypassing the eviction-only `demanded()` / `inUse()` skip when `!claimWaiting`) once decode moves past `promptReplayBoundary` (`Engine.cpp:888-891, 1499-1546`). Once those `32` tail pages land (`~0.1–0.3 s` async behind decode), `trimWindows()` trims `[982..986]` (`4–5` pages) to `Slim` with zero decode stall.
   - Remove unconditional `KV_COPY_AUDIT` / `KV_LOCAL_RESTORE` `fprintf` calls; expose clean counters (`local_window_trims`, `local_window_restores`) in `CacheSnapshot` / `Status.cpp` if needed.

#### File Touchpoints
- [`runtime/engine/RuntimeResources.mm`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/RuntimeResources.mm#L772-L780): remove `config.lanes != 1` guard; add config/CLI toggle (default on when non-null `disk.kv`).
- [`runtime/engine/KvCache.hpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/KvCache.hpp) & [`runtime/engine/KvCache.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/KvCache.cpp#L437-L445): `tailFull()` and `orders()` checking `!entry.foreignCopy && entry.copyForm == kv::PageForm::Full && entry.transfer != Transfer::Draining` (factor into an `exactFullCopy` helper as in `disk-window-codex.patch`) on `windowPins`.
- [`runtime/engine/Cache.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/Cache.cpp#L2586-L2685): 2-lane-safe `restoreRequest` extending `unspilled` for unshared `Slim` tails plus private-`Full` disk restore on active/held `Slim` tail pages; wait on private page restores in `active.pendingRestores` before admission; strip `stderr` audit spam.
- [`runtime/engine/WriteBehind.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/WriteBehind.cpp#L55-L95): allow background tail persistence for windowed `!persistent` replay points when `!claimWaiting` and disk quota allows.
- Unit tests ([`dev/tests/engine/engine_cache_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_cache_test.cpp), [`dev/tests/engine/engine_sim_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_sim_test.cpp), [`dev/tests/engine/kv_page_cache_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/kv_page_cache_test.cpp)): test concurrent Lane 1 holding shared `Slim` page while Lane 2 branches back & restores `Full` private page (verify bitwise restored local planes + sabotage test mutating the active/shared guard).

---

### 3. Design #2: Fine-Grained Extents for Hybrid Slimmable Layouts + Runway Reclamation (Candidate B)

> **Goal:** Eliminate `57–104 MiB` of intra-extent slack inside `active_bytes`, eliminate the `+143 MiB` `lanes=1` (`extent=25`) vs `lanes=2` (`extent=18`) extent overshoot, cut empty runway `allocated_bytes` (`126–175 MiB` -> `~28 MiB`), and let every single `5 MiB` trim in Candidate A return RAM at `24–36 MiB` granularity instead of waiting behind `108–150 MiB` extents.

#### Technical Constraints from Source
- `SplashKvLayer` (`runtime/metal/abi/KvExtent.h:93-105`) encodes one shared `extent_pages` for every page form (`Full` and `Slim`) in a `KvPool` (`PageStorage::Extent`, `PageStorage.cpp:54`). Keeping `extentPages` uniform across `Full` and `Slim` inside `PageStorage` requires **zero changes to Metal shaders or `KvExtent.h` ABI**.
- For Inkling BF16, `Layout::extentAlignmentPages() == 1` (`PagedKv.hpp:273-281`), because `dataBytesPerLayerPage() = 65,536 B` already equals `kExtentRegionAlignmentBytes` (`64 KiB`), preserving optimal Apple GPU alignment at every integer `extentPages >= 1`.

#### Concrete Design
1. **Slimmable-aware extent target (`runtime/ops/PagedKv.hpp:116, 286-328`):**
   - Keep `kAllocationExtentTargetBytes = 128 MiB` untouched for non-slimmable / `Int8`-scale layouts (`Qwen3.8-Flash-Next`, `Qwen3.6`, etc., preserving all existing capacity pins).
   - For `slimmable()` (`windowedLayers && !spillable()`) BF16 layouts (Inkling-2-Mini), where `Full` (`6 MiB`) and `Slim` (`1 MiB`) differ 6× in size and `Full` count during decode hovers cleanly around `34–40` pages:
     - Parameterize `targetExtentBytes(layout)` (or `kSlimmableAllocationExtentTargetBytes = 24 MiB`, clamping `minimumExtentPages` to `3` [`18 MiB` Full / `3 MiB` Slim] and `maximumExtentPages` to `6` [`36 MiB` Full / `6 MiB` Slim], aiming for **`extentPages = 4`** [`24 MiB` Full, `4 MiB` Slim] or configurable `3..6`).
     - Check startup runway: with `extentPages = 4`, `ExecutionLimits::runwayPages(4, 2)` aligns cleanly to the `64`-page floor (`16` Full extents × `24 MiB` = `384 MiB` vs `72` pages / `432 MiB` today at `ext=18`).
     - Verify `poolExtents` (`RuntimeResources.mm:1269-1278`): at `hardBudget = 16.8 GiB` and `Slim = 4 MiB` (`extentPages = 4`), `poolExtents <= 4,300` -> `<= 17,200` global page IDs (`uint32_t`, vastly below `std::numeric_limits<uint32_t>::max()`), while the per-extent page index (`[0..3]`) uses 2 bits (vastly below `SPLASH_KV_PAGE_INDEX_BITS = 14`, i.e., `16,383` max pages/extent); active at 32k uses `9 Full + 248 Slim = 257` `MetalBuffer` allocations (`~172` at `extentPages = 6`).
2. **Post-prefill empty runway trim (`runtime/engine/Engine.cpp` / `Cache.cpp`):**
   - When all requests enter decode (`!spillingPrompt()` and no active prefill lane), release surplus empty `Full` extents (`pool_.reclaimEmptyExtents(false, 1, PageForm::Full)`), matching what `ClaimClass::Host` already happens to do incidentally in `t1-baseline` `base2` (`allocated - active = 18 MiB`), saving an additional `108–150 MiB` `allocated_bytes` / `phys_footprint` (`24–36 MiB` with `ext=4..6`).
3. **Update MemoryPlan / Test Expectations:**
   - Update Inkling-specific extent/runway expectations in `dev/tests/engine/engine_memory_plan_test.cpp` and `model_execution_plan_test.cpp` (while leaving Qwen3.5/3.6/3.8 plans byte-identical!).

#### File Touchpoints
- [`runtime/ops/PagedKv.hpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/ops/PagedKv.hpp#L112-L116): add `slimmable()` extent target helper (`minimumExtentPages`, `maximumExtentPages`, `extentPagesFor`, `mostOverExtents`).
- [`runtime/engine/MemoryPlan.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/MemoryPlan.cpp#L459-L466): picks `extentPages = 4` (or `6`) deterministically for both `lanes=1` and `lanes=2`.
- [`runtime/engine/Cache.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/runtime/engine/Cache.cpp#L2386-L2447): reclaim idle empty `Full` extent once all active requests are decoding (`trimWindows` / decode transition).
- [`dev/tests/engine/`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine): add `PagedKv` unit test verifying `extentPages == 4` for Inkling BF16 (`64 KiB` alignment check + sabotage failing if non-aligned) and unchanged `Qwen` layouts.

---

### 4. Measurement Plan for the Coordinator

Because source worktrees prohibit loading models (`WORKER-RULES.md`), the coordinator validates Designs #1 and #2 serially using the existing `kvbench.py` harness on port `19321` under `/private/tmp/claude-501/kaplumba-disk.lock` (Studio stopped with `SIGTERM`, restored afterwards via `restart-studio-backend.sh`):

1. **Build & Unit Tests (`kvhalf-a` / combined build dir):**
   - Run the engine test suites covering [`engine_memory_plan_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_memory_plan_test.cpp), [`model_execution_plan_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/model_execution_plan_test.cpp), [`memory_audit_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/memory_audit_test.cpp), [`kv_page_cache_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/kv_page_cache_test.cpp), [`elastic_kv_pool_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/elastic_kv_pool_test.cpp), [`engine_cache_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_cache_test.cpp), and [`engine_sim_test.cpp`](file:///Users/zayaantaha/.kaplumba/work/kvhalf-b/dev/tests/engine/engine_sim_test.cpp), including sabotage checks for Design #1 (2-lane concurrent `Slim` restore safety) and Design #2 (`64 KiB` extent alignment & unchanged dense Qwen plans).
2. **Interleaved Speed + Memory A/B (`5` interleaved reps at Studio flags, `--verify-rows auto`, `--max-concurrent-requests 2`):**
   - Arms: `base2` (stock 1.7.3 `lanes=2`), `candA2` (Design #1 alone, `lanes=2`), `candB2` (Design #2 alone, `ext=4` &/or `ext=6`), `candAB2` (Designs #1 + #2 combined, `lanes=2`), plus `candAB1` (`lanes=1` parity check).
   - **Cold & branch-back suite (`kvbench.py` `r1, r2, r3`):** Record medians + ranges of `kv_active_MiB`, `kv_alloc_MiB`, `full`, `slim`, `footprint_MiB`, `r1_ttft`, `r1_tps`, `r2_ttft`, `r3_ttft` (branch-back).
   - **Multi-turn checkpoint suite (matching `decode-samples.json`):** Extend `kvbench.py` with a 3-step growth conversation (`8k -> 32k` with checkpoints at `4,096` and `8,160`, sampling `/status` during 32k decode) to measure the **`~360–376 MiB` multi-turn gain** directly on live engine counters!
   - **Concurrency collision test (2 lanes):** Run Request A streaming `32k` decode holding shared `Slim` prefix `[0..981]` while Request B branches back to `8,160` simultaneously on Lane 2 — verify zero assertion/corruption, exact `/status` `kv.window` counts, and bounded `r3_ttft`.
3. **Token-Identity Gate (`det2` vs `candAB2_det` with `--verify-rows all`):**
   - Compare `text_hash` (and greedy token IDs) across `base2_det` vs candidate arms on `r1`, `r2`, `r3`, plus the concurrent 2-lane branch-back prompt; require **100% bitwise text identity**.
4. **Acceptance Check & Spec Reporting:**
   - Verify no regression outside run-to-run spread on `r1_tps`, `r1_ttft`, `r2_ttft`, and `r3_ttft`.
   - Record measured active KV (`~1,204–1,224 MiB` cold / `~1,208–1,212 MiB` multi-turn) alongside the mathematical proof in §R3 explaining why `<= 50%` (`657 MiB` / `792 MiB`) is provably unreachable without breaking exact BF16 attention or decode speed.
