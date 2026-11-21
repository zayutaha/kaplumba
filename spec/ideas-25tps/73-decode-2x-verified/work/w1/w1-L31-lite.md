# w1-L31-lite — L31 (read size / alignment / merging adjacent reads), stance: literature

Read-only: no model, no build, no write outside this file. Paper mechanisms are recalled from knowledge (the stance forbids web); on-disk mechanisms come from `reference/omlx`. **No paper's or reference engine's claimed speedup is used in gain arithmetic** — every number below is from `FACTS.md` with `path:line`, or from an on-disk source with its own `path:line`, or is labelled DERIVED/GUESS.

## Headline verdict

**0 surviving idea records.** Every read-size / alignment / read-merge method I can name from the 2023–2026 SSD-offloaded-MoE literature is either (a) already shipped in Splash, (b) already on `FACTS.md` §Dead with a measurement at the target config, or (c) bounded far below 24.4 tok/s by the calibrated frame. The single mechanism with independent on-disk evidence of a large transport win — positional `pread` over reader pool vs page-by-page `mmap` gather — is *already what Splash does* (`FACTS.md:82-88`), so it contributes nothing new here.

## Survey — literature read-size / alignment / merge methods, checked against this repo

| Work / method (papers from memory; oMLX from disk) | Exact? | Status at 10.7 GB here, with source |
|---|---|---|
| **oMLX on disk** (`reference/omlx/docs/MoE_Expert_Offload.md:147-166`): positional `pread` on a small reader pool, ≤512 MiB payload in flight, serial install in miss-seen order; abandons `MADV_RANDOM` slab gather that faults one 16 KiB page at a time. MEASURED *there*: 0.23 → 9.3 GB/s expert fetch, decode/layer 362 → 9.1 ms (`:164-166`); a 16 KiB-page memmap path reads at 0.4 GB/s (`:288-291`) | yes — positional byte reads, serial install keeps LRU/eviction identical (`:150-153`) | **Already shipped.** Splash uses `pread`/`preadv`, 16 KiB-aligned, QOS user-interactive, 8+6 reader threads, demand-first queue (`FACTS.md:82-88`; `ExpertStore.cpp:80,293,301`). The exactness trick (serial install order) is Splash's fixed combine order (`w1-L35-lite.md:50`). Not new. |
| **LLM-in-a-flash** (Apple 2023) — row/column bundling: pack a matrix row (or the same input index across experts) contiguously so one page-aligned flash read is a usable unit; demand paging at page granularity | yes (weights unchanged) | Bundling = co-activation layout (`w1-L30-lite.md`, L30) + the packed-expert file, both already present; the single-iovec merge variant is KILLED on **bytes** (+14% MB/tok), not layout (`w1-L31-arch.md:9,22`; `w1-L31-phys.md:26`). Owner L30/L31-arch/phys. |
| **FlexGen** (Sheng et al. 2023) — zig-zag schedule, coarse-grained block transfers that accept over-read to get large sequential reads | yes for dense (all weights used) | MoE is sparse per token: a coarse block over-reads the unselected experts. Byte budget is ÷2.56 (`FACTS.md:33`), so over-read is forbidden. Same kill as "bigger reads" (wait 80.5→85.6 ms, bytes 239→287 MB; `w1-L31-phys.md:22-23`). |
| **PowerInfer-2** (2024) — neuron-cluster streaming with fine-grained aligned reads, compute-on-arrival | streaming exact | Enabling premise (within-expert sparsity) is absent here (`w1-L35-lite.md:29`); compute-on-arrival ≤3.2 ms/cycle <5% gate (`w1-L20-lite.md:41`). Not a read-size mechanism here. |
| **Pre-gated MoE** (Hwang et al., ISCA 2024) — gate early, overlap expert fetch with preceding-layer compute | yes (prefetch only) | That is L20/L21 lookahead; shipped depth-1, deeper/wider dead (`FACTS.md:80,114`). Not a read-size mechanism. |
| **io_uring / SPDK / kernel-bypass I/O** — batched submission, registered buffers, reduced per-read syscall cost | yes (transport only) | **Platform kill:** this box is macOS/darwin (env), where io_uring/SPDK user-space NVMe drivers do not exist. Splash's aio reader pool already batches; "aio/QD>4/sorting null or worse" (`w1-L31-arch.md:12`). No transferable mechanism. |
| **NVMe multi-queue / reader-count tuning**, elevator/SCAN offset sorting, F_NOCACHE-vs-cached toggles | yes | All on dead list with at-config numbers: reader count (`FACTS.md:119-121`, `72…/tasks.md:23-25`), sorting/QoS/F_NOCACHE (`w1-L31-arch.md:12-14`), page-cache double-copy (`FACTS.md:118`). |

**No work in this survey survives de-duplication.** This is a de-duplication verdict, not a claim the papers are wrong: on Splash each mechanism is shipped, measured dead at 10.7 GB, or its enabling premise (sparsity, over-read headroom, Linux kernel) is false.

## Frame check — why even a perfect L31 is < 24.4

From `FACTS.md:128-149` (all DERIVED on its numbers): `wall_cycle = G + B(1−f)/R`, G = 32.73 ms/cycle, R = 4.84 GB/s, f = 0.301, B = 472.6 MB/tok × 2.055 tok/cycle ≈ 971 MB/cycle (`FACTS.md:14-15,131-132`). Today 12.19 tok/s (`FACTS.md:12`). L31 touches only R and the per-read host term; it cannot change bytes/token, hit rate or τ.
- Absolute ceiling of ALL SSD-rate levers (L31+L32 together): R→6.69 GB/s (`FACTS.md:86`) gives 15.3 tok/s (`FACTS.md:140`) — +25.7%, i.e. **12.19 × 1.257 ≈ 15.3 tok/s**, far below 24.4.
- L31's own realisable bound ≈ +1% (≈12.3 tok/s) per the physicist report (`w1-L31-phys.md:38`); the one byte-saving A/B at this config (piece splitting) *lost* 5–7% tok/s (`w1-L31-arch.md:10`).

So no read-size/alignment/merge mechanism can be a component of a 2x plan even in the best case. My verdict is independent of the survey de-duplication: the frame alone closes L31.

---

### IDEA (evaluated KILLED offline — do not schedule) — single contiguous positional read of a packed expert, deinterleave in the existing GPU repack kernel

- **lens / stance:** L31 read size & merge / literature. This is the one literature mechanism with independent on-disk evidence of a large transport win: oMLX measured positional contiguous `pread` at 9.3 GB/s vs 0.23 GB/s for page-by-page gather (`reference/omlx/docs/MoE_Expert_Offload.md:164-166`), and 0.4 GB/s for a 16 KiB-page fault path (`:288-291`). The killed Splash merge used a 5-iovec gather at 1,588 MB/s vs 3,270 MB/s contiguous (`w1-L31-arch.md:9,22`; `w1-L31-phys.md:26-27`).
- **mechanism:** `planPackedReads` (`wt-59-t4i/runtime/model/PackedMerge.hpp:64-82`) already proves gate/up/down are contiguous in the shipped packed file. Instead of a 5-span `readFileGatherSelective` (`ExpertStore.cpp:1889-1907`), issue ONE `pread` of `[gate…down]` into a contiguous staging span (tail slack absorbs pad gaps) and change the MoE repack kernel's source offsets to deinterleave into today's three destinations. Fixed per-expert/per-projection combine order unchanged.
- **exact because:** byte-identical native projection bytes reach the same staging places in the same order; pad gaps land in slack no kernel reads; router, acceptance rule, combine order and sampling unchanged. The merge A/B itself confirmed identical output hashes (`merge-seq-ab.md:6,10`).
- **memory delta:** 0 MB — reuses existing tail slack; staging footprint unchanged.
- **gain arithmetic (DERIVED; result NEGATIVE):** read count falls ~3→1 per expert, but the calibrated model has **no read-count term** (`FACTS.md:129-135`); the only host saving is dispatch overhead 0.041 ms/cycle (`FACTS.md:119`) = 0.020 ms/token at τ 2.055 → +0.03% tok/s. The merged path is MEASURED at +14% MB/tok (277→317, `merge-seq-ab.md:5`): 472.6 × 1.14 = 538.8 MB/tok → 14.76 + 0.142 × 538.8 = 91.3 ms/tok → **10.95 tok/s (−10%)**; the live A/B was worse (−35%, `w1-L31-arch.md:9`). Even a perfect single-iovec path keeps the byte penalty.
- **dead-list check:** closest = SPLASH_PACKED_MERGE kill, MEASURED 3× at target (`w1-L31-arch.md:9`; `69…/implementation_notes.md:330-339`; `merge-seq-ab.md:5-10`) and `70/SHORTLIST.md:85-92`. Changed condition claimed: oMLX's 9.3 vs 0.23 GB/s and the killed 3,270 vs 1,588 MB/s show the *transport* is fixable. **The change does not rescue it** — the killer is bytes (+14% MB/tok), not the syscall; that penalty is measured at the target config.
- **cheapest offline test:** no model. Re-count merge-eligible neighbours in the current `experts.idx` (the phys report's MEASURED re-parse already finds projections adjacent, `w1-L31-phys.md:45-53`; the "0/24,576 eligible" census is stale), then use `SPLASH_EXPERT_SLOT_TRACE` (`ExpertStore.cpp:1880-1887`) to sum exact pad-gap bytes and confirm the +14% is structural. Sabotage: zero the gaps in the summariser; it must then report 0% inflation. Kill if contiguous rate <3,000 MB/s or overread >1%.
- **confidence:** **low (KILLED offline).** The transport win is real in oMLX and in a microbench, but Splash already uses positional reads, and every at-target A/B shows the byte penalty dominates. Even if it worked, L31's frame ceiling is 15.3 tok/s (`FACTS.md:140`).

## Exactness contribution (not a gain)

oMLX's serial-install discipline (`reference/omlx/docs/MoE_Expert_Offload.md:150-153`) and its note that residency changes can fork tokens across configurations (`:292-295`) are the same caution as L35's (`w1-L35-lite.md:50`): in Splash the fixed-order combine (`moe.metal:451-476`) means transport/layout changes do **not** fork greedy output. This de-risks the merge idea's exactness but does not change its byte-driven kill.

## Confidence on the verdict

High: the frame ceiling (`FACTS.md:140`) independently closes L31 below 24.4, and each literature method is mapped to a shipped feature, an at-config measured kill, or a false premise (Linux-only I/O, within-expert sparsity, over-read headroom). Low only on the precise internal methods of recalled papers — irrelevant, because even a perfect version of the family is below target.
