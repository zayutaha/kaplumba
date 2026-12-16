# inkling-32k-1gb-trim

## Goal
Reduce the Splash engine's total process/service memory footprint (`phys_footprint`) for Inkling-2-Mini by at least **1 GiB (1,024 MiB)** at a 32k-token context across **all active phases** — cold 32k prefill peak, multi-turn 32k prefill peak, steady 32k decode, cached follow-ups, branch-backs, and idle multi-chat Studio — with **zero quality loss** and **zero speed or TTFT loss**.

## Standing context & inherited user constraints
- User directive (`/goal`, 2026-12-02): *"Work on making inkling more memory efficient without affecting speed or TTFT we need less memory footprint (without quality loss too). Try to get rid of 1gb+ at 32k somehow"*.
- Inherited constraints from `AGENTS.md §8`, `spec/inkling-memory-trim/spec.md`, `spec/inkling-32k-footprint/spec.md`, and `spec/inkling-kv-half-32k/spec.md`:
  - **Target hardware**: Apple M4 Pro, 24 GiB unified memory, 20 GPU cores, 273 GB/s. No new/external hardware.
  - **Target models & Studio launch**: Inkling-2-Mini (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` and live Studio `Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf`), Splash engine (`~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`), `--max-memory 17G --max-context 65536 --kv-format bf16 --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2`.
  - **Deployed baseline (`72e0554` + `Protocol.hpp` `maxImageSpans=128`)** already ships 5s vision weight idle release, 30s prefill scratch idle release, and 4-page slimmable BF16 KV extents:
    - Cold 32k prefill peak service footprint: `~14,720–14,973 MiB`
    - Cold 32k decode service footprint: `~13,497–14,211 MiB` (steady ~13,527 MiB)
    - Cached follow-up (`r2`) / branch-back (`r3`/`r4`) peak: `~13,550–13,990 MiB`
    - Multi-turn 32k peak / decode: `~15,045 MiB` / `~13,840 MiB`

## Non-goals / restrictions
- **No quality loss**: No KV cache quantization/rounding, no lossy weight quantization, no shortened sliding window (`1024` tokens), no reduced max context (`65536`), no shrinking `--expert-memory` below `8G` (prior sweep proved `-20%` to `-33%` decode slowdown at `7G`/`6G`).
- **Bitwise exactness**:
  - Greedy generated token IDs under `--verify-rows all` must match baseline on cold 32k requests, follow-ups, branch-backs, and concurrent 2-lane overlap.
  - Raw float32 `/v1/judgments` logits at ~32k+ context must match baseline bit-for-bit.
  - Lossless packed embeddings must reconstruct every BF16 word bit-for-bit.
- **No speed or TTFT regression**: Interleaved A/B (`A B A B ...`, >= 5 pairs) medians for `r1_ttft`, `r1_prefill_tps`, `r1_tps`, `r2_ttft`, `r3_ttft`, `r4_ttft` must stay within (or beat) baseline run-to-run spread.
- **No moving RAM between buckets** (e.g., no `mmap`/file-cache tricks that just shift bytes into macOS wired/file cache and shrink the expert arena).
- **One model process at a time** (kernel `flock` on `/private/tmp/claude-501/kaplumba-disk.lock`).

## Requirements
- **R1 (Lossless 12-bit Packed BF16 Token Embedding)**: Pack BF16 `token_embd.weight` using dynamic per-table 15-exponent base window + 8-bit sign/mantissa + sparse escape directory, decoded on the GPU via runtime-compiled Metal (`newLibraryWithSource`, zero `xcrun metal` dependency). Saves `~220 MiB` across **all** phases (prefill peak, decode, follow-up, branch-back, idle) with bitwise-identical output.
- **R2 (Early Prefill Scratch Release + Compact Cached Prefill)**: Release full prefill arenas shortly (`100 ms`) after prefill completes while decoding, and switch both `PrefillArena` and `Inkling2LoopSteps` to a compact 1-chunk layout (`<= 128` new tokens) for cached follow-ups and branch-backs. Saves `~1,086 MiB` during steady decode and `~950–1,000 MiB` during follow-up/branch-back with ~2–4 ms restore time.
- **R3 (Liveness Aliasing in Full Prefill Scratch)**: Overlay non-carried mixer/gate scratch in `Inkling2LoopSteps` (`messages`, `mixed`, `gateConcat`, `gateForget`, `gateGain` = `188.74 MB`) onto `PrefillArena` MoE expert buffers (`expertOutput`, `groupedInput`, `expertIntermediate` = `188.79 MB`), and overlay draft context prefill buffers (`ContextProjected`, `ContextHidden`, `ContextKv` = `27.27 MB`) onto `MoE groupedInput`, saving `~206 MiB` directly off cold & multi-turn prefill peaks with zero arithmetic or dispatch change.
- **R4 (Rolling Local KV Admission + Releasable Ring + Post-Prefill Empty Extent Trim)**: Wire `RollingPrefillKv` (`Cache::ensureRollingTokens`) into `Engine::prepare` / `Engine::growLane` for single-lane multi-chunk prefill commands, make the rolling window ring releasable (`ReleasableScratch` / released when prefill ends), and reclaim empty `Full` KV extents when transitioning out of prefill. Saves `~636+ MiB` right at 32k prefill peak and eliminates `~687 MiB` of lingering empty `Full` extents during initial decode.
- **R5 (2-Lane-Safe Disk-Backed Passed Full Checkpoint Tails + Idle Multi-Chat Eviction)**: Productionize 2-lane-safe Candidate A (`privatePages` full restore on active/shared `Slim` tails + proactive background write-behind of passed tails when `!claimWaiting`) and add R8 idle drop of disk-backed non-active conversations (protecting the newest chain + its tail and active lanes). Saves `~320+ MiB` in multi-turn 32k and `1–2+ GiB` in multi-chat Studio idle.
- **R6 (Verification & Deployment)**: Unit tests (including ASAN/UBSAN and Metal fixtures with recorded sabotage failures per `AGENTS.md §3`), deterministic token-ID & float32 logit gates, interleaved 5-pair A/B benchmarks on cold & multi-turn 32k (plus image/PDF attach and 2-lane concurrency checks), and safe deployment to Studio with rollback backup.

## Acceptance criteria
- Service `phys_footprint` (`engine + python server + lockf`) reduced by **`>= 1,024 MiB` (`>= 1 GiB`)** at 32k in **every active phase**:
  - Cold 32k prefill peak (`r1` peak): `>= 1,024 MiB` lower than deployed `72e0554` baseline.
  - Cold & multi-turn 32k decode (`r1` steady decode): `>= 1,024 MiB` lower than deployed `72e0554` baseline.
  - Cached follow-up (`r2`) & branch-back (`r3`/`r4`): `>= 1,024 MiB` lower than deployed `72e0554` baseline.
- Greedy token IDs (`--verify-rows all`) and `/v1/judgments` raw float32 logits match baseline identically on cold 32k prompts; 2-lane concurrency, image/PDF attach, and multi-turn branch-backs pass with zero assertions or corruption.
- Interleaved A/B medians for TTFT, cold prefill tok/s, decode tok/s, follow-up TTFT, and branch-back TTFT show no regression beyond measured spread.
- All unit tests and sabotage checks pass and are documented in `implementation_notes.md`.
