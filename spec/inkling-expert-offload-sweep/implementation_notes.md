# Implementation notes

- 2026-11-28: User's standing request is to continue reducing expert-memory use while preserving exact weights/KV and improving sampled decode/prefill on the same Mac; no external hardware or launcher edits.
- Baseline from `spec/inkling-performance-100tps/evidence/baseline-summary.md`: active expert cap 8 GiB, 2,567/3,072 experts resident; process peak footprint 15 GB; sampled decode 54.3–62.6 tok/s; cold prefill 587.5–624 tok/s. Full 100/1,000 targets are not met.
- T1 must distinguish the expert-weight streaming/cache from `--max-cache-disk 0` chat-state cache; do not assume the latter changes weight reads.
- At the start of the sweep the existing model and Studio used the 8 GiB expert cap; lower-cap tests and restoration are recorded below.
- T1 Luna confirmed `--expert-memory` is the supported RAM expert-arena control; missing routed experts are read from file-backed stored projections/packed-expert files. There is no explicit CPU-memory vs SSD-streaming selector. `--max-cache-disk` only controls chat/KV state, not expert files. Warm OS file-page-cache reads are an inference, not a selectable Splash mode.
- Luna could not establish a safe restart path because the running process is not launched by `splash-studio`/`splash-chat`. Coordinator read-only inspection recorded the live `server.server` argv, cwd, binary, model dir, and launch flags; the temporary direct restart using those arguments is validated below. Only `--expert-memory` changed; persistent launcher/config were untouched.
# T2 — Safe restart procedure and identities (2026-11-28)

Validated direct, temporary starts from:
`/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26`

Model directory:
`/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057`

The exact restore command was:

```sh
./python/bin/python3 -m server.server \
  /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057 \
  --model local/inkling-2-mini --port 9321 --binary ./engine/splash \
  --max-memory 17G --max-context 17408 --kv-format bf16 \
  --verify-rows auto --max-concurrent-requests 1 --max-cache-disk 0 \
  --expert-memory 8G
```

Only `--expert-memory` changed during candidates. Original process stopped before each new process; engine PID and ready status were checked before sending traffic. Restored service reports model SHA-256 `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`, loaded layout SHA-256 `7c5b89bd0dc9bdab18863b12be93614562ad72a0d8e0a3c43191eaa4622538a3`, build id `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV with no quantization, and expert cap `8,589,784,592` bytes. No persistent launcher or service settings were edited.

## T3 — Lower-cap screen (2026-11-28)

Screened `--expert-memory 7G` and `6G` serially through Studio gateway port 18821, then restored 8G. Both changed only the expert cache cap; `max-memory 17G`, context 17408, BF16 KV, verify rows auto, concurrency 1, and disk cache 0 stayed fixed. Model target/layout/build hashes stayed unchanged.

- 7G startup log: 2,236/3,072 expert slots, 6,696 MiB slot floor and 7,166 MiB store. Ready-status footprint before requests: 11,858,722,816 current / 12,203,032,576 peak bytes. Screen: prose 45.2, code 47.9, cold 7,892-token prompt 44.9, cached 7,920-token follow-up 49.2 tok/s; follow-up cache 7,872 tokens.
- 6G startup log: 1,900/3,072 slots, 5,657 MiB slot floor and 6,127 MiB store. Ready-status footprint before requests: 10,747,098,640 current / 11,088,183,296 peak bytes. Screen: prose 39.2, code 36.4, cold 7,892-token prompt 37.9, cached 7,920-token follow-up 44.6 tok/s; follow-up cache 7,872 tokens.
- Baseline seed-1 prose/code were 58.9/54.8 tok/s. Baseline 8K follow-up was 57.8 tok/s at 8,167 tokens, so that comparison is directional because the candidate follow-up had 7,920 tokens. Both cache candidates are clearly slower; 6G is slower than 7G on every screen case. Startup footprints saved about 1.1/2.2 decimal GB versus the restored 8G startup snapshot.
- The complete table and limitations are in `evidence/cap-screen-2026-11-28.md`. Runtime did not expose per-run expert hit rates in the status/log output. No candidate passes the no-regression requirement, so the sweep stopped before 5G and below. No full 100/1,000 throughput target is met by these settings.
- The final 8G service is ready on port 9321 (PID 318 at verification); `/status` confirms BF16 with no quantization, same hashes, 8,589,784,592-byte expert cap, and normal system pressure. Gateway root on 18821 returned HTTP 200; port 3000 has no listener.
- Final Studio smoke: root HTML identifies `Unsloth Studio · Splash`; a streaming `/v1/chat/completions` request through port 18821 returned streamed chunk events from `local/inkling-2-mini`. This was only a connectivity smoke (3-token limit), not a decode-speed or browser UI acceptance run. Previous screenshot/UI acceptance evidence remains in `spec/inkling-academic-svg/evidence/`.

## Whole-service fresh-start baseline

On 2026-11-29, stopped only the idle Inkling API/native process and started the same build with the same model, BF16 KV, 17,408 context, 17 GiB process limit, and 8 GiB expert setting. At ready, before any user request, `/usr/bin/footprint -f bytes --noCategories` measured the native engine at 13,218,696,624 bytes, HTTP API at 590,891,504 bytes, and Studio gateway at 27,394,696 bytes. Total 13,836,818,984 bytes, 5,836,818,984 above the 8 GB total goal. Splash reported zero active KV bytes and one allocated KV extent of 157,286,400 bytes. Weights were loaded and had not been idle-released. Startup expert allocation was 8,589,784,592 bytes including 492,830,720 bytes of staging. The plan budgets 639,844,352 bytes of vision weights and 1,149,845,504 bytes of shared prefill scratch. Even eliminating both allocations plus the empty KV extent would leave a gap of about 3.89 GB, using their reported sizes as an optimistic estimate. Existing lower expert cap results show a substantial speed penalty.

The fresh startup status shows 1,484 resident experts across 2,567 allocated slots, an 8,096,890,880-byte slot arena, and 492,830,720 staging bytes. A uniform-slot estimate puts unused startup capacity at 3.42 GB. This is a capacity estimate, not measured reclaimable footprint: layouts may differ, and allocator residency must be checked. The fixed expert option sets floor equal to cap. `runtime/model/ExpertStore.cpp` uses allocated buffers below the floor and reserved buffers above it, with chunk-level materialization. Thus the next candidate is separating cache capacity from up-front residency while retaining space for the same experts during inference. Existing chunking may be too coarse, and any new allocation on the first request must be included in the latency gate. Even the unused-slot estimate combined with vision/prefill/empty-KV savings leaves roughly 0.47 GB to find. Do not count reclaiming pages already excluded by OS footprint or count idle release as ready memory.

Allocation probe on the same Mac: `swift spec/inkling-expert-offload-sweep/evidence/metal-empty-buffer.swift` measured 850,151,056 bytes before allocation, 850,167,440 after allocating an untouched 256 MiB Metal shared buffer, and 984,745,736 after writing its first 128 MiB. Untouched capacity added only one 16 KiB page; written pages accounted for about 128 MiB. `MetalBackend.mm:1352` uses the same Metal shared allocation for expert chunks. This standalone probe does not submit GPU work or replicate Splash's startup accesses. It invalidates assuming unused slot capacity automatically maps to physical savings. The next measurement must account for pages actually written or made resident by startup warmup before changing floor geometry.

GPU follow-up on the same Mac: `swift spec/inkling-expert-offload-sweep/evidence/metal-gpu-buffer.swift` first used a separate 16 KiB control buffer to initialize the command queue. OS footprint was 143,721,264 bytes with the 256 MiB test buffer untouched, 412,238,664 after a GPU blit wrote just 16 KiB of it (+268,517,400), and 412,255,048 after writing half (+16,384). Thus one GPU use can charge the whole Shared buffer even though CPU-only touches charge by page. Blit is a standalone proxy, not an exact production compute binding test. This favors testing smaller separately bound chunks and delaying untouched chunks rather than changing CPU page initialization inside the same buffer. The existing explicit expert cap fixes the floor (`runtime/engine/StreamedMemoryPlan.cpp:292`), and `runtime/model/ExpertStore.cpp:1214–1245` maps the floor to live chunks. Measuring a lower ready footprint must retain baseline first-reply and steady decode performance and exact weights, and must distinguish ready versus active memory.

Production binding audit: `runtime/ops/MoE.cpp:175,184,264` declares all live expert planes for each routed compute pass; `:428` supplies the live planes to the repack pass. `ExpertChunks::keep` changes the number visible as a contiguous prefix; the ABI caps it at 48 per size (`runtime/metal/abi/MoE.h:174`). Merely retuning chunk size while preserving the explicit floor keeps the same reachable buffers. A viable startup experiment needs fewer live chunks through warmup and controlled growth, or an exact command resource list limited to the chunks actually reached. The latter needs routed-slot information before encoding resources, which GPU-built routing does not currently expose at that stage; forcing a readback may regress speed. This rules out a chunk-size-only patch for the measured gap.

T5 controls audit: auto starts at 85% of its cap or 100% with spill (StreamedMemoryPlan.hpp:89, ExpertChunkLayout.hpp:34). In the optimistic case of the same 8 GiB cap, an 85% floor is only about 1.29 GB lower before chunk rounding. MemoryGovernor.cpp:512,533 calls ledger growth separately from the startup sizing choice. The previously measured 4 GiB fixed store was around 8.2 GB process footprint with 22.8–23.7 tok/s (spec/inkling-performance/tasks.md T3-A). A smaller floor needs independent growth behavior and a matched first-request test; re-running a smaller fixed cap does not test this.
