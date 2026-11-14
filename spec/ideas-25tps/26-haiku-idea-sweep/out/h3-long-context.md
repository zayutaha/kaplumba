# h3-long-context: how cost moves with chat length (research only, no runs)

Angle: KV, attention, PLE, multi-turn reuse, exact prefix/turn caching.
Cycle numbers are from the spec (SSD 50, GPU 38, host 7.5, signal 3.5, encode 1.3 ms = 100 ms).

## Verdict up front
Chat length barely moves the 100 ms cycle at chat sizes. The only context-growing
GPU read ceiling is ~1% at 8k. Multi-turn reuse is a TTFT lever, not tg/s.

## Facts checked in code
- Gemma-class config: 60 layers, every 6th is full attention (`crates/engine/src/config.rs:280-300`),
  sliding_window 1024, 16 KV heads x 256 on sliding layers, 4 KV heads x 512 on full layers
  (`config.rs:280-286`).
- Full layers reuse raw K as V (`crates/engine/src/model.rs:804`), so one stored tensor per full position.
- GPU KV is FP16 `[capacity][stream_len]` (`crates/engine/src/gpu_cache.rs:3-12`); sliding caches ring,
  full caches grow (`gpu_cache.rs:23`, `:245-281`).
- PLE table `per_layer_token_embd.weight` streams from file, row cache 23 MiB, per-token row lookup, so
  independent of context (`spec/ideas-25tps/25-ple-read-path/implementation_notes.md`).
- Kaplumba server reuses the cache only for the identical same-chat transcript, else replays the whole
  transcript (`crates/server/src/worker.rs:557-575` `can_reuse_chat_cache`; fallback `from_transcript` at `worker.rs:694-720`).
- Splash runtime (`~/.kaplumba/dev/wt-stack/runtime/`) already has `SPLASH_IDLE_REPLAY`, `SPLASH_KEEP_LANE`
  (`runtime/main.mm:221-226`), an SSD prefix cache (`main.mm:204`, `--max-cache-disk`), and a sliding-window
  draft ring (`runtime/metal/kernels/decode/draft.metal:160,522`). Prefix reuse is partly built already.
- Not verified: the splash model's own layer config. The numbers below use the Gemma config above; the
  cycle budget is the spec's (splash). Treat them as a bound, not a measurement.

## Arithmetic (fp16 K/V, one read per decoded token, 273 GB/s)
Sliding layers, constant once the chat passes 1024 tokens:
  50 layers x 1024 window x (16 heads x 256 x 2 B K+V = 16 KB) = 800 MB/token = 2.9 ms ideal.
Full layers, grows with position P:
  10 layers x P x (4 heads x 512 x 2 B = 4 KB, K only) = 40 KB x P per token

| context P | full-layer read | time at 273 GB/s | share of 100 ms |
|---|---|---|---|
| 2k  | 82 MB  | 0.3 ms | 0.3% |
| 8k  | 330 MB | 1.2 ms | 1.2% |
| 32k | 1.3 GB | 4.8 ms | 4.8% |

So the context-dependent part of decode is ~1.2 ms at 8k. Sparse or top-k attention on full layers
could save at most that, about 1% at 8k. Not worth building.

If the GPU attention kernels can run during the 50 ms SSD wait, the 1.2 ms is hidden entirely. Whether
they do is not known from the spec's serial accounting. It is an offline check, not a build.

## Ideas

### Idea 1: exact cross-turn prefix restore for edit / branch / other-chat turns
- Mechanism: when `can_reuse_chat_cache` fails (edit, regenerate, another chat, idle eviction), restore the
  longest exact token prefix of the cached transcript and prefill only the suffix, instead of the whole
  transcript (`worker.rs:694-720` today replays everything).
- Evidence: `worker.rs:557-575`, `worker.rs:678-720`. The `from_cached_prefix` path already exists for the
  exact-match case, so the LCP variant reuses the same entry point.
- Metric: TTFT only. tg/s gain is 0 by construction. Replay cost is prefill, not decode.
- Estimate: replay of an 8k transcript costs one prefill pass. Count how often a turn is a non-identical
  extension of a cached prefix in the chat dumps. That fraction times prefill time = TTFT saved.
- Why not dead: not on the dead list. Idle-turn prefetch (14) was killed as a tg/s lever, a different thing.
- Cheapest offline test: replay the chat dumps through a prefix matcher (no model). Report the fraction of
  turns that share a token prefix with a cached transcript but are not identical. Zero GPU use.
- Risk: exactness. Restoring a prefix must match the byte-identical KV of a fresh prefill. The existing
  test that pins `can_reuse_chat_cache` (`worker.rs:933`) is the nearest existing template; no exactness test for `from_cached_prefix` was found.

### Idea 2: prefetch full-layer KV attention work into the SSD wait (tg/s ceiling ~1%)
- Mechanism: issue the full-layer attention kernels for the next token while expert reads are in flight.
- Estimate: at 8k saves up to 1.2 ms of 100 ms = +1.2%. At 32k up to +4.8%, but chats are rarely that long.
- Why not dead: not in the dead list. But the ceiling is small and it needs the GPU/SSD overlap that
  item 20 (missing-33ms) says is mostly absent: kernels 38.3 ms and SSD wait 50.0 ms are serial in the
  accounting.
- Cheapest offline test: trace from `KAPLUMBA_GPU_PROFILE=1` at 2k and 8k prompts (existing traces only),
  then check whether attention kernels overlap the SSD-wait window. No model load needed if traces exist.

### Idea 3: none. Sliding-window KV is context-independent after 1k tokens (2.9 ms constant).
Nothing to gain there. Recorded so nobody re-derives it.

## Dead ends and negatives
- Context-length cost: ceiling ~1% at 8k. Not worth a kernel rewrite.
- PLE: per-token row lookup, context-independent. Nothing here (see 25-ple-read-path).
- KV quantization is excluded by AGENTS.md section 8 (splash's default INT8 KV is in a different lineage; do not port it).

## Best idea
Idea 1 (exact prefix restore). It is TTFT-positive, tg/s-neutral. The only tg/s-positive item is Idea 2
at <=1.2% at 8k. Neither moves 17.7 toward 25 tok/s. The honest read is that the 25 tok/s gap sits in
the 50 ms SSD wait, not in context.

No model loaded. No build. No repo edits outside this file.
