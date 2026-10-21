# Checkpoint startup verification cache and 32k context default

Status: approved for implementation on 2026-10-21.

This spec supersedes the earlier 16k default policy in
`spec/4bpw-coherence-memory-pressure` for the shared `bits >= 4.0` context
default. Its other memory, admission, and performance acceptance criteria are
unchanged.

## Goal

Reduce repeated startup delay for verified 4 bpw column-major checkpoints by
avoiding a full payload rehash when a persistent verification record proves the
checkpoint files have not changed, and make the default context 32,768 tokens
for the existing 4 bpw-and-above policy category across CLI, interactive chat,
and server routes.

## Non-goals and restrictions

- Do not skip the full byte hash on a cache miss, invalid cache, or detected file
  identity change.
- Do not claim the cache detects an intentional content replacement that
  preserves all recorded filesystem identity fields. This limitation is
  explicitly accepted; the checkpoint is a local trusted artifact.
- Do not change quantized weights, tensor math, sampler behavior, KV format,
  pinning plan, or model output quality.
- Do not quantize KV or reduce the manifest's first-run integrity checks.
- Do not change 3 bpw's existing 32,768-token default.
- Do not weaken memory admission for CLI, benchmark, chat, or server loads.
  Chat uses normal admission by default. Preserve the explicit
  `KAPLUMBA_FORCE_LOAD=1` override for users who choose to bypass admission.
- Do not raise the hard context ceiling above 32,768 or ignore the checkpoint's
  declared positional limit.
- Cache write failure is non-fatal after successful full verification; it must
  cause a full hash again on the next launch.

## Requirements

1. On a cache miss, invalid cache, or changed checkpoint, verify every
   destination file against the repack manifest's size and BLAKE3 digest before
   accepting the checkpoint.
2. Store a versioned verification record under the user's Kaplumba cache
   directory, outside the checkpoint tree. Key it by canonical checkpoint path
   and manifest digest. Record every destination file's path, size, device,
   inode, modification time, and change time at nanosecond precision.
3. On a possible cache hit, enumerate the checkpoint tree, reject symlinks and
   unsupported entries, and compare the complete file set and recorded identity
   fields. Reuse the manifest file digests only when every identity matches.
4. Atomically write cache records. Ignore malformed, stale, unreadable, or
   unwritable cache records and fall back to full verification. A concurrent
   file change during hashing must prevent caching and fail or retry safely.
5. Emit a clear verification status distinguishing full hash from cache hit,
   then report elapsed verification time and bytes hashed. Do not label the
   checkpoint as loading before reporting the verification stage.
6. Set the default context to 32,768 tokens for all quantization rates currently
   grouped as `bits >= 4.0`, across CLI generation, interactive chat, and server.
   Keep the existing 3 bpw default at 32,768.
7. Preserve the `KAPLUMBA_CONTEXT_LIMIT` lower override, clamp to model metadata,
   and retain the global hard ceiling of 32,768. Prompt plus requested
   generation must still fit the effective context.
8. Continue to estimate admission using the selected context and existing KV
   geometry. Every route, including interactive chat, can reject a 32k load
   before payload mapping when the estimate does not fit. The explicit
   `KAPLUMBA_FORCE_LOAD=1` override remains available.

## Acceptance criteria

- A cold verification hashes all destination bytes and writes a valid cache;
  a warm verification hashes zero destination payload bytes and reports a cache
  hit.
- Deliberate test mutations to content, size, timestamps, inode, file set,
  manifest digest, and cache contents either invalidate the cache and trigger
  full verification or fail closed. Test mutation must be observed failing
  before restoration.
- A symlink or unsupported checkpoint entry is rejected on both cold and warm
  paths.
- A cache write failure does not bypass full verification and does not make
  loading fail solely because caching was unavailable.
- Startup logs identify verification, cache/full-hash path, byte count, elapsed
  time, and subsequent model-loading/admission phases.
- Unit and integration tests show all routes use the 32k default for `bits >=
  4.0`, 3 bpw remains 32k, lower environment overrides work, model metadata
  clamps the limit, and admission estimates use the effective context.
- Existing repack integrity tests, context-boundary tests, and relevant CLI and
  server checks pass. A normal-admission full-model chat run reaches the 32k
  context boundary without changing the generated output for shared short
  prefixes, when host admission allows it. No forced load is required for this
  acceptance criterion.
- Warm-start timing evidence confirms the cache path avoids reading the
  approximately 20 GB checkpoint payload; no claim is made that the first cold
  hash is eliminated.

## Open questions

None. User confirmed the cache tradeoff and 32k scope on 2026-10-21, then
selected normal admission for interactive chat after the 32k run increased
system swap. The explicit force-load environment override remains opt-in.
