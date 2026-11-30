# T3 — Inkling memory and speed feasibility

Read-only audit completed 2026-11-30. No service request, model load, benchmark, build, or product-source edit was made.

## Decision

The recorded Inkling service does **not** meet any of the three simultaneous goals. T2 measured sampled decode at 54.3–62.6 tok/s and cold prefill at 587.5–624 tok/s (`spec/inkling-performance-100tps/evidence/baseline-summary.md:5-28`). A separate fresh-ready whole-stack capture measured 13,836,818,984 bytes with zero active KV, 5,836,818,984 bytes above the 8,000,000,000-byte cap (`spec/inkling-expert-offload-sweep/implementation_notes.md:41-45`).

This is a measured current-state deficit, **not a proven irreducible minimum**. The 10,491,508,240-byte target-weight accounting is not a resident-memory lower bound: Splash streams routed experts from stored files and places only a bounded subset in its expert arena. Conversely, mapped-file experiments do not prove pages can be evicted while retaining speed. Existing results show that simply shrinking the expert cache cuts decode substantially. No result proves either that 8 GB is impossible or that streaming can meet both speed goals with exact weights.

## What the evidence establishes

### Baseline and recorded runtime configuration

- T2 identifies target local/inkling-2-mini, target hash b79c514d…c4a2, layout hash 7c5b89bd…38a3, build ID src-0fd8c23c…0240cf0, BF16 unquantized KV, and executable hash 06c55c7c…d08f9b (`evidence/baseline-summary.md:1-3`). Decode used temperature 1, top-p 1, top-k 50. All nine 256-token samples missed 100 tok/s; all four cold-prefill sizes missed 1,000 tok/s (`:5-28`).
- The saved T2 status snapshot reports current 13,716,193,280 and peak 15,262,842,880 bytes, but this is a process/status view, not a documented gateway+API+engine sum or a synchronized measured-KV subtraction (`evidence/baseline-summary.md:30-34`, `evidence/runtime-status-baseline.json:1-25`).
- Read-only process metadata recorded Splash args --max-memory 17G, --max-context 17408, --kv-format bf16, --max-concurrent-requests 1, --max-cache-disk 0, --expert-memory 8G; Studio gateway on 18821, API on 9321, native engine child (`spec/inkling-expert-offload-sweep/t1_runtime_audit.md:9-10`; validated launch `implementation_notes.md:11-28`). This audit did not contact them. max-cache-disk 0 concerns chat/KV state, not expert-weight streaming (`implementation_notes.md:5-7`).
- Coordinator correction during review: current process argv, inspected with `ps` after T3 completed, has `--max-context 65536`, `--max-cache-disk 4G`, and `--max-concurrent-requests 2`, while T2/fresh-start used 17,408, 0, and 1. The current build ID is `src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514`, versus T2 `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`. Model hash, layout hash, BF16 KV, and 8G expert setting match the saved status. Current status also reports idle weight release. The saved 17,408-token performance/footprint measurements are therefore not a matched baseline; re-capture active runs on the current build/config before any A/B. T3 did not contact the service.
- Fresh-start capture: engine 13,218,696,624 B, API 590,891,504 B, gateway 27,394,696 B; total 13,836,818,984 B; active KV 0 B; one allocated KV extent 157,286,400 B (`spec/inkling-expert-offload-sweep/implementation_notes.md:41-44`). Empty extent capacity is not active KV and must not be subtracted. This ready-state stack exceeds the cap before active KV exists.
- Model status reports target weights 10,491,508,240 B, draft 428,015,616 B, vision 639,844,352 B, shared prefill 1,149,845,504 B, shared decode 47,038,464 B, and expert cap 8,589,784,592 B including 492,830,720 B staging (`evidence/runtime-status-baseline.json`, identity and streamed_experts). These are runtime plan/allocation counters, not independently verified resident physical bytes.

### Inkling-specific lower expert-cache results

The serial cache screen held model/build/KV/config fixed except expert cap. At 7 GiB, ready footprint was 11,858,722,816 B and decode screens were 45.2/47.9/44.9/49.2 tok/s. At 6 GiB it was 10,747,098,640 B and 39.2/36.4/37.9/44.6 tok/s. Comparable baseline prose/code were 58.9/54.8 tok/s and cached 8K was 57.8 tok/s (`spec/inkling-expert-offload-sweep/implementation_notes.md:30-38`; exact table `evidence/cap-screen-2026-11-28.md`). These are screens, not full acceptance. They show a simple lower cap misses speed; they do not characterize better eviction, prefetch, or lower resident floors with unchanged capacity.

A later source audit found a 3,465,606,672-byte minimum expert geometry despite smaller requested floors, with 8.69–8.85 GB total ready footprint. One first-request sample at the lower floor fell from 48.4 tok/s/659 ms TTFT to 14.2 tok/s/1,501 ms, a fail-first latency screen rather than matched parity (`implementation_notes.md:53-57`). Requested floor is not equal to reclaimed physical bytes.

## Sound macOS measurement for the 8 GB gate

Capture one synchronized whole-stack interval per run and retain raw per-process records:

1. Identify gateway, API/server, and native engine PIDs from saved process metadata, without HTTP inspection. Record PID/parent, executable, args, model/build IDs, and start/end times.
2. During ready, each prefill, and decode, sample /usr/bin/footprint -p PID -f bytes --noCategories for all three processes at the same cadence (e.g. 1 s), retaining maxima and timestamps. For controlled newly launched processes, /usr/bin/time -l “peak memory footprint” is a per-process peak cross-check, not a live attach measurement.
3. Sum per-process phys_footprint as a conservative charged-stack number. Separately inventory resident file-backed model mappings using vmmap/mapping metadata with backing object/file identity, offset, and resident-page count. Deduplicate pages by backing object plus page offset across processes before reporting physical resident model pages. Do not add mapped-file resident pages to phys_footprint a second time. Report both the summed-footprint ceiling and deduplicated mapping view; if identity is unavailable, report an upper bound/range, not false precision. Shared framework pages may also complicate task-ledger sums.
4. Subtract only engine-reported **active KV bytes at those same timestamps**, including target/draft KV and active resident KV pages where applicable. Record allocated capacity, active pages, cache pages, and free pages independently. The saved Splash status exposes distinct KV fields (`evidence/runtime-status-baseline.json`, kv); do not subtract capacity, reclaimable/free pages, empty cache pages, or disk-backed KV as active bytes. The Rust engine’s KV resident_bytes includes key, value, and position arrays (`crates/engine/src/kv_cache.rs:86-100`) but is not this Splash server’s accounting path.
5. Gate on the maximum across the request interval of whole-stack active memory minus synchronized measured active KV. Include model-file pages exactly once, whether charged through a task ledger or counted from mappings.

Limitations: phys_footprint is the appropriate per-process OS metric for resident/compressed/wired Metal allocations, but is neither a synchronized process-tree aggregate nor necessarily an exact physical-page sum. T2 did not use /usr/bin/time -l; its footprint reading was rounded GB (`baseline-summary.md:30-32`). /usr/bin/time -l reports the wrapped process peak; it cannot attach to an existing process tree, and parent/child peaks must not be added if the parent already includes children. /status memory_actual is useful engine allocator detail, not the full Studio stack; budget fields are planned/allocated accounting, not physical residency. RSS/ru_maxrss misses Metal allocations (`crates/engine/src/metrics.rs:20-25,132-154`). File length and virtual mapped size are not resident memory; excluding all clean mapped pages is also wrong. The mapped-image service trial failed its pressure/cache-floor and visible-output/speed screen (`spec/inkling-expert-offload-sweep/implementation_notes.md:81-89`).

## Lower-bound and streaming conclusion

There is **no defensible hard resident lower bound from weight-file bytes**. The target weights count is 10.49 GB, but routed experts are stored and fetched on demand. Source comments distinguish logical tensor bytes from actual page residency and describe clean mapped pages (`crates/engine/src/weights.rs:822-870,1058-1125`). The OS can evict clean file-backed pages. Whether this preserves 100 tok/s depends on access locality, faults, storage bandwidth, and cache policy; no Inkling result establishes it.

The measured practical gap is large. From the 13.84 GB ready stack, even optimistically removing all 639.8 MB vision allocation, all 1,149.8 MB prefill scratch, and the 157.3 MB empty KV extent leaves about 3.89 GB to find (`spec/inkling-expert-offload-sweep/implementation_notes.md:43`). This screening arithmetic mixes planned allocations and a non-active KV extent; it is not a formal lower bound or valid KV subtraction.

A production MoE fixture using anonymous versus file-mapped backing showed bitwise equal nonzero output and warm timing ratio 1.0003. Separate fixture processes differed by about 573 MB peak footprint, with ~35k page faults and no block reads (`implementation_notes.md:63-71`). It establishes warm parity for that fixture, not lower whole-host RAM, cold-storage speed, or service-level savings. The whole-service mapped-image trial was rejected after memory-pressure/cache-floor and visible-output/speed failure (`:81-89`). Exact-weight eviction/streaming without speed loss remains possible in principle, not proven here.

## Ranked next routes

| Rank / route | Metric and evidence | Risk / unknown | Proof gate |
|---|---|---|---|
| 1. Profile 8 GiB cache misses; improve resident set/prefetch while preserving capacity. | Most plausible route toward decode plus memory if duplicate/unused residency can be removed. Status has 99.3% lifetime decode vs 86.0% prefill hit rate, 161,927 decode reads, and 1.18 TB lifetime decode reads (`evidence/runtime-status-baseline.json`, streamed_experts.decode). No numeric gain established. | Lifetime counters do not attribute T2 latency. Existing cache is ARC; read path uses F_NOCACHE and prior research found prefetch gaps. A new policy can increase misses. | Capture per-request routes, hits/misses, bytes and waits on exact build; change one policy at a time. Same exact weights/KV, outputs, interleaved A/B, actual stack footprint and all three goals required. |
| 2. Reduce prefill scratch by chunk geometry/liveness, then idle-release it. | Inkling scratch is 1,149,845,504 B; extension chunks account for 457 MB. Standalone attach/first-touch measured ~19 ms and <=35 ms (`spec/inkling-memory-trim/research_prefill_scratch.md:1-5,13-20,79-96`). Helps ready/idle memory; smaller chunks may reduce active footprint. Allocation reduction alone does not speed kernels. | No Inkling chunk-count speed measurement; scratch idle-release does not reduce active-inference footprint. Chunk 4→2 estimated <=1.6% 8K and <=1.2% 16K cost, not a gain. | Existing T11 poison/sabotage tests do not cover model-backed runtime wiring/A-B (`spec/inkling-memory-trim/implementation_notes.md:86-112`). Test exact output, ready and active memory at all lengths, first post-idle request, TTFT and cold prefill. |
| 3. Profile-driven exact prefill compute optimization. | Direct route to 1,000 tok/s: Inkling profile puts 53–56% of GPU time in MoE gate/up/down; observed 8K/16K rates ~608.4/587.7 tok/s (`research_prefill_scratch.md:73-75`, citing `spec/inkling-prefill-profile/profile_report.md:36-37`). | Not necessarily the live build; kernel changes risk numerical drift and memory tradeoffs. | Profile exact build; optimize one dominant kernel, pass reference/identity gate with sabotage, paired cold 1K/2K/8K/16K runs and footprint. |
| 4. File-backed expert buffers. | Fixture parity and ~573 MB process-footprint reduction (`implementation_notes.md:63-71`). Could make clean pages reclaimable. | Full service trial failed; clean pages may remain in OS cache; fixture did not test cold faults or whole-stack memory. | Only revisit with default-off service trial, resident-page/host-pressure accounting, exact outputs, and full latency gates. |

Reject lower fixed expert cache alone (measured decode regression), weight/KV quantization or BF16/sampler changes (prohibited), observed-mismatch ANE/CPU split, and speculative decode unless distribution-exact. Larger scratch/chunk variants need memory and full output gates. Inkling vision-release work also showed timing-adaptive scheduling can change output despite byte-exact local restoration (`spec/inkling-memory-trim/implementation_notes.md:77-84,114-123`); test the full request path.

## Safe first-candidate and final A/B sequence

Use one model process only. For a reversible candidate, interleave matched runs:

```text
stock A1 -> candidate B1 -> stock A2 -> candidate B2 -> stock A3 -> candidate B3
```

1. Write/amend the focused spec before implementation; change one route only. Keep model/build identity, BF16 KV, sampler, context, cache and gateway fixed unless that exact setting is the candidate.
2. Run non-model unit/reference/exactness checks first. Sabotage each claimed coverage path and observe a diagnosable failure; restore before live inference.
3. Replace the sole engine only while idle; verify prior engine is gone, start exactly one with recorded argv, confirm identity/KV/readiness, and send traffic only through the existing Studio path. Never load a second engine to check.
4. Pair identical decode prompts/seeds and cold-prefill lengths/salts. Record each sample, cache state, TTFT, throughput/spread, synchronized per-process footprints, and active/allocated/free KV at ready and throughout requests. Do not compare cache hits with cold misses.
5. On regression or identity mismatch, stop the candidate and restore stock. Final acceptance repeats all 9 sampled decode and 12 cold-prefill runs, exactness/quality checks, one-process Studio smoke, and the 8,000,000,000-byte non-KV gate at every length with resident model pages counted once.

## Conclusion

The measured stack is 5.84 GB over the non-KV cap before any active-KV subtraction. Throughput is also well below both thresholds. Evidence rejects “just lower the expert cache” and rejects file size as a hard floor. The next work should preserve cache capacity while profiling its misses, independently test prefill-scratch reductions, and profile an exact prefill-kernel improvement. No route has a measured projection that jointly reaches 100 tok/s, 1,000 tok/s, and 8 GB; single-process A/B is the proof gate.
