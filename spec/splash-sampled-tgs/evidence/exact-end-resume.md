# exact-end-resume: reply-boundary checkpoint from decode rows (SPLASH_DECODE_CHECKPOINT)

Status: investigated at wt-packed 97e41e5, NOT implemented. Reading only; no model run.
Conclusion: neither "keep the lane" nor "publish a composite from decode rows" can meet
"bit-identical to cold" with the code as it is. Blockers below, with path:line.

## Facts from the code
- Decode step (Runtime.cpp:2752 swapDecodeParity): after a step the lane's current cell holds the
  GDN state at the step's start position L (before its own rows); the `retained` (<=8) rows wait on the
  tape (QwenState.hpp:286-291, pendingRows). Cell state at an arbitrary committed C = cell(L) + tape fold;
  no per-row states are kept (the tape holds conv/kv/decay/beta inputs, folded by the NEXT step).
  A state exists in a cell only where a step starts, i.e. at B only if L == B (no row-by-row copy exists).
- Decode does not write the context window: "decode the rings alone, which leaves the window behind"
  (QwenState.hpp:66-68, advanceDraftContext windowed=false at Runtime.cpp:2765). A cached composite must
  have a complete, current 2048-token window (QwenState.cpp:635-644 validateLengths). Hidden rows for
  decoded positions are not retained anywhere after the cycle, so a decode composite cannot be sealed.
- Decode GDN (decode/gdn.metal) and prefill GDN (prefill/gdn.metal) are different kernels, so their
  fp32 states are not guaranteed bit-equal. A decode-derived state is therefore not "exact vs cold" by
  construction. (Reply KV published today is also decode-written; GDN is why the cache keeps a junction.)
- Keep-lane has the same two problems (pending tape rows, stale window) plus the four concerns listed
  by the previous agent (Runtime::end/releaseLane/suspend, per-request re-keying, cache_.endRequest KV
  ownership, rollback count == committed count).

## Why the capture slot idea fails
1. Alignment: B is reached at a step start only ~1/avg_retained of the time (~30%). Forcing it means
   truncating `retained` on the GPU-resident verify result (anchor chain, draft ring lengths, RNG
   uniforms), a new decode invariant with no way to test here.
2. Window: see above; needs a new window-less composite kind (relaxed validateLengths, restore with
   restoreDraftState=false -> empty draft context, lower acceptance on the follow-up turn).
3. Exactness: unverifiable without a model run and likely false (different kernels).
4. Memory: a request-owned reserve() (cell + window) is allocated mid-decode, raising peak by one state
   unless taken from the idle pool, which is empty while the lane holds its buffers.

## What is exact today
Idle replay (SPLASH_IDLE_REPLAY, Engine.cpp:2658-2680) recomputes the floor32 state by a real prefill, so it is
bit-identical to cold and publishes a full composite (window included). 97e41e5 made its memory in-service;
the earlier "memory refused at 0 tokens" failures predate it. The cheapest next step is to re-measure it
(follow-up `cached` must reach floor32(reply end) and TTFT ~3 s), not to add a second mechanism.

## If a decode-derived state is still wanted (needs user waiver of bit-identity)
Window-less composite at B where L == B, opportunistic, flag SPLASH_DECODE_CHECKPOINT, counter
decode_checkpoints_published; acceptance test is NOT bit-identity but greedy token-id identity over 6 turns.
Not started; needs the waiver first.
