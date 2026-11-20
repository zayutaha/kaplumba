# Agent research spec — beat 15 GB speed at fixed memory

## Goal
Find an **honest** way for the 11.46 GB / 2,736-slot config to exceed the 15 GB config's
~15 tok/s, or at least gain ≥1.5 tok/s, with **no increase in app Memory, Wired Memory,
Cached Files, or swap**.

## Hard restrictions
- No mlock, no file-backed Metal arena, no wired-memory hiding, no re-quantization,
  no quality loss, no KV quantization, no new hardware.
- No model runs by agents (GPU is serialized; coordinator runs any needed benchmark).
- Agents may read code, specs, and run offline simulations only.

## Known state (see parent spec implementation_notes.md)
- Current: 12.1–12.5 tok/s, 11.46 GB, 2,736 slots, page-cache flags wired in splash-chat.
- 15 GB config: ~15 tok/s, 4,464 slots.
- Offline: LRU 53% hits at 2,362 slots vs Belady 74%; no causal policy tested captures the gap.
- Exhausted: I/O threads, prefetch limit, packed file, packed merge, replacement policies,
  lookahead depth, eviction policies, verify-rows all (fails), nonMma (slower).
