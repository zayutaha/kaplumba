# Brief: genuine decode tg/s boost for Qwen3.8-Flash-Next GSQ-RCO IQ3_S (prose)

## Model and machine
- Target: Qwen3.8-Flash-Next-GSQ-RCO-abliterated IQ3_S ("splash-iq3", SC117 re-upload of ISTA-DASLab GSQ-RCO; verified copy `~/.kaplumba/models/.qwen38-sc117/IQ3_S/`, 2 shards, SHA256 in `.qwen38-sc117/SC117.list`) (80B-A3B-class MoE, 48 layers, 10 routed experts/token + shared expert, ~2.0 MB per routed expert, experts ~51 GB on disk). Old Studio selection `.resolved/7dd3f727…` has BROKEN target symlinks (→ missing `splash-iq3-abliterated`); its draft links are fine. Packed expert-major sidecar for this exact file: `~/.kaplumba/models/.qwen38-sc117/packed/experts.{bin,idx}` (73,728 regions verified).
- Drafter: incoai Qwen3.8-Flash-Next-DFlash2 safetensors, loaded 8-bit (SPLASH_DRAFT_Q8=1; int8 codebooks need SPLASH_DRAFT_CODEBOOK_INT8=0 on wt-rebuild — the kernel is missing), block speculative decoding, verify rows adaptive (sampled max 8).
- Engine: custom C++/Metal "splash" (`~/.kaplumba/dev/wt-rebuild`, the only source). The tuned binary stack-s110 hangs under macOS 27 (Metal compiler), but wt-rebuild builds (`make -j10 build/splash`, ~40 s) and runs since the Dec 15 pipeline prewarm (see `~/.kaplumba/jobs/qwen38-30tps/continuation`). Launcher with the best env: `~/.kaplumba/bin/splash-chat` (ENGINE_ENV block).
- Apple Silicon Mac, single NVMe SSD: raw ceiling ~4.8 GB/s (F_NOCACHE, 0.7 MB pieces, QD≥4 ≈ 4.5 GB/s).

## Hard rules
1. ZERO quality loss: greedy output byte-identical to target-only greedy; sampled = exact rejection sampling. Every change: identity test on/off + a sabotage that makes the test fail.
2. Genuine speed: measured on long, varied prose (story / essay / argument, ≥768 tokens), not repetitive or easy text. ABAB interleaved, ≥3 pairs, report medians and spread; keep only if median gain > spread.
3. Memory: baseline (steady phys_footprint, without context growth) ≤ 12 GB. Everything above that is reserved for context/KV. 0 swap growth. No hiding memory in the page cache (cached file pages count as used).
4. One model process at a time (GPU/disk lock `~/.kaplumba/gpujobs`, `kaplumba-disk.lock`). Restore Studio (Inkling) after.

## Where speed goes (measured)
- Best: 14.63 tok/s (stack-s110, 10.575 GiB peak, 4540M expert memory, packed experts). Typical 12–14.
- Cycle ≈ 100–140 ms for ~1.9 tokens: GPU kernels ~40 ms (MoE 16.7, dense 15.2), SSD read wait ~50 ms, host/signal ~8.
- bytes/token ≈ 213 MB = ~177 MB needed + ~40 MB wasted speculative. Bytes/token = (1 − kept-hit) × 10 × 48 × 2 MB.
- Kept (resident) hit with production LRFU ≈ 80–81%; Belady at same capacity 87.5%. Ready-when-needed ≈ 86%.
- Cache-size curve (spec 22): +2.3 GB slots → +6 pt hit (~+14% tg/s), +4.7 GB → ~+28%.
- SSD is close to saturated during read waits and idle ~22% of the cycle (while GPU computes and nothing is known yet).
- GPU-only ceiling ≈ 47 tok/s. Draft acceptance α1 ≈ 0.71; tau 1.88–1.95 tok/cycle.

## Already tried (do NOT re-propose without saying why it would differ)
KILLED / no gain:
- Prefetch & prediction: shadow-routing prefetch (79–88% agreement), token-table prefetch, margin over-prefetch, trained expert predictor (router already 67–80%), Markov predictor, deeper lookahead chain, early-ahead, read-ahead depth sweeps, lookahead-row discount (−3%), late-prediction rescue, lost/duplicate reads (≤1.8%), demand-priority reads (already in), PC fast lane (−13%), resident-first (−13%), keep-cancelled lane.
- Cache policy: layer-aware eviction, hot-pin, LFU, learned cache, perfect-cache research, co-partner cache (−1.8%), co-activation (+0.6 pt), speculative admission isolation (−3..−13%), draft-guided retention (≤3.5%), per-layer slots (+2.2%, small keeper).
- Page cache: double-copy (engine uses F_NOCACHE), page-cache admission tiers (spec 97, killed: real page cache is bigger than the sim), elastic mlock tier (−24%, footprint +3.5 GB), expanding reclaimable page cache (7–7.5% slower). Cache-swarm "exclusive two-tier" idea came from spec 96 and died in 97.
- SSD: reader count, ahead readers (4–6 best), spec read depth cap, piece size, gate+up fused file (2 vs 3 reads, no diff), hot-core layout, expert-major repack (≤0.07%), direct-to-arena reads, zstd/lz4 (experts incompressible, 0.995).
- Verify/draft: fixed verify rows (−6%), verify-all (slower), wavefront/staged verify (≤2%), resident-row gate (≤2.9%), multi-candidate/tree verify (net slower), prompt-lookup co-drafter, drafter fine-tune ×4, drafter steering/neuron edit, residency-biased drafter (≤6.5% ceiling), draft temperature tweaks (1.2 kept), ANE drafter (no-go), self-draft from resident experts (9–17% error).
- GPU/host: dense dispatch fusion (≤4.6 ms), MoE tile variants, wrapper overhead (0.4 ms), CPU experts on arrival, decode one command buffer, pipelined load (spec 92, not deployed), CPU/GPU co-compute.
DEPLOYED (already in the baseline): LRFU half-life 2048 with lookahead votes, packed expert-major file, 1-layer partial-sum lookahead, projection overlap (gate/up before down, +3.2%), reader spin-poll (+2.4%), PLE nocache + verify trim (+4.6%), mlock, 8-bit drafter (+6.5%), slot floor + draft temp 1.2, tuned per-layout slots, token table.

## What is new now
- Budget is 12 GB baseline instead of 10.7 GB: ~1.3 GB more for expert slots or anything else.
- wt-rebuild engine runs again on macOS 27 (prewarmed pipelines) and is source-modifiable.
