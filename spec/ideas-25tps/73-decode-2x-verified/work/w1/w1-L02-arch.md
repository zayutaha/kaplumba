# L02 / archaeologist — memory reshuffle into the arena

## Scope verdict (read this before the ideas)

The whole MOVABLE pool in the FACTS §Memory ledger is, at most:

| candidate | MB | exact? | source |
|---|---:|---|---|
| SSD state staging buffer | 119 | yes if the write path is dormant / buffer ownership only | FACTS §Memory ledger; `RuntimeResources.mm:704-719` |
| drafter selector codebooks BF16→int8 | 125 | **no** — quantization change, sampled exactness unproven; no half-built path exists (codebooks are copied as stored, `DFlashDraft.cpp:449-457`, `DraftCheckpoint.cpp:24-26`) | FACTS §Memory ledger |
| KV resident (idle, int8, context-sized) | 109 | already int8; no format change allowed | FACTS §Memory ledger |
| one prefill scratch chunk | 129 | yes, but **peak-only**; D06 showed resting footprint unchanged | `RuntimeArenas.hpp:71-81` |

≈0.48 GB absolute ceiling, of which ~0.35 GB is exactness-safe. Using the only validated local slope — 2362→3000 slots = +638 slots → +6.8 pp LRU hit (69 `implementation_notes.md:130-136`) ⇒ ≈0.0107 pp/slot, ≈5.3 pp/GB — 0.35 GB buys ≈+1.9 pp hit. With the calibrated flags-ON marginal cost 0.142 ms/MB and 409 routed/token × 2.405 MB/read (FACTS §Speed relation, §Model shapes): +1 pp hit ≈ −9.8 MB/token ≈ −1.40 ms/token ≈ +0.21 tok/s. So **all of L02 is worth ≈+0.4 tok/s (+3%) at the very best, DERIVED, and ≈+0.25 tok/s for the exactness-safe subset.** Even a full doubling of the arena (to 4464 slots, LRU 74.2% = Belady@2362) costs +4.2 GB — ~12× the entire movable pool — and yields only ≈19.7 tok/s (FACTS §What 2x requires). **L02 cannot be the path to 24.4; it is at most a small stackable.** The real levers are SSD overlap and page-cache fraction (FACTS §Frame).

The engine archaeology does confirm why: `decodeExpertBudgetBytes()` (`RuntimeResources.mm:1317-1330`) already asks for the full 18.75 GB decode-phase cap, min'd with `configuredMemoryLimitBytes`; growth is not policy-blocked, it is **cap-blocked**. The only engine-side way to make room is to shrink another charged component, and the ledger says none of them is large.

---

### IDEA 1 — Reclaim the auto-opened SSD state-staging buffer (119 MB) for the arena

- lens / stance: L02 memory reshuffle / archaeologist (find a mechanism that is charged at load but dormant at 10.7 GB).

- mechanism: `runtime/engine/RuntimeResources.mm:704-719` sets `stateStagingBytes = stateBytes` whenever the automatic SSD-cache quota is at least `SlotFile::slotBytesFor(stateBytes)`, regardless of whether any request ever spills a GDN state. The shipped launcher passes no `--max-cache-disk` (`~/.kaplumba/bin/splash-chat:69-76`), so the automatic tier opens and the buffer is charged (FACTS: 0.119 GB). It is a single extra state copy (`runtime/model/QwenState.hpp:132-142`), used only by the state's write to the disk tier (`QwenState.cpp:58-71,265`). At 10.7 GB with `--kv-format int8`, `--max-context 16384`, one chat lane and no KV spill, no answer needs the state tier. Two variants: (a) **exact**: stage the write into a transient slot of an already-resident lane-state cell instead of a dedicated buffer — same bytes, same state file, same point in the command; only buffer ownership changes. (b) **feature-loss**: lower the automatic state-tier quota below one state so `stateStagingBytes = 0` (`RuntimeResources.mm:713-719`); only admissible after offline proof that no shipped-preset request writes state.

- exact because: variant (a) changes no arithmetic and no state-file content — the copy is bitwise and completes before the borrowed cell is reused; variant (b) removes a path that is off the answer's critical path, but is only exact if the offline census shows zero state writes for the preset. No tokens, no sampling distribution, no format change.

- memory delta: −119 MB state staging → +119 MB expert arena ≈ 59 slots at 2.006 MiB/slot (FACTS §Model shapes). Total stays 10.70 GB.

- gain arithmetic: +59 slots × 0.0107 pp/slot = +0.63 pp LRU hit (69 `implementation_notes.md:130-136`, DERIVED) ⇒ reads/token 409×0.0063 = 2.58 fewer × 2.405 MB = −6.2 MB/token ⇒ × 0.142 ms/MB = −0.88 ms/token ⇒ 81.85→80.97 ms/token ⇒ **12.19→12.35 tok/s, +0.16 tok/s (+1.3%), DERIVED**. Optimistic flags-OFF sweep slope (9.7→12.75 tok/s per +6.8 pp = +0.45 tok/s/pp) would give +0.28 tok/s; use the lower, calibrated figure. Both are ≪ cross-run spread ±0.2–1.0 (FACTS §Baseline).

- dead-list check: nearest is FACTS §Memory ledger "state staging (−0.119 GB, feature loss)" and D04 (72 T13, high-water slack <150 MB kill). Changed condition: variant (a) is **not** a feature loss and was never proposed — `RuntimeResources.mm:709-711` charges the buffer at load even when the tier is idle, and the earlier work only considered deleting the tier. If (a) cannot be proven bitwise-safe, drop (b): it is the already-known feature loss and stays dead.

- cheapest offline test: (1) read `/status` in `BASE` (`…/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json`) to confirm `state_staging_bytes` equals the 0.119 GB figure; (2) census the saved 4-turn chat logs / state cache directory for any state-file write in the shipped preset — if zero, variant (b) is admissible; (3) static lifetime audit of `QwenState.cpp:265-300,347-375` to show the staging copy never overlaps the borrowed cell's reuse. No model load, no build.

- confidence: low — mechanism is citable and exact on paper, but the predicted +0.16 tok/s sits inside the measured run-to-run spread, so it is not distinguishable in the required ABAB×3 live test.

---

### IDEA 2 — Route the existing prefill-scratch trim into the arena by killing the lend sink

- lens / stance: L02 memory reshuffle / archaeologist (flag-gated scratch trim exists, but its bytes go to the wrong place).

- mechanism: `RuntimeArenas.hpp:71-81` (`SPLASH_PREFILL_GROUP_CHUNKS=1..4`, "prefill arena shrinks by about 129 MB per chunk dropped") and `:175-183` (`SPLASH_PREFILL_ARENA_ROWS`, default 2048 for ExpertMajor) already trim prefill scratch behind flags — never A/B'd at 10.7 GB for arena growth. Today the headroom is captured by `Runtime.cpp:683-694` `lendSlots()` (with `SPLASH_PREFILL_STAGING_PLACES`, default 320, growing staging too), and `Runtime.cpp:4011-4013` **skips `growExpertArena` whenever `slotsLent()`** — this is precisely D06's inert result (72 T08). Changed condition: pair the trim with disabling the lend sink, and use the normal decode-phase transition (do **not** set `SPLASH_EXPERT_DECODE_BYTES`, which would turn on `shrinkBeforePrefill` — `ModelFactory.hpp:156-159`, `RuntimeResources.mm:1362`) so released scratch becomes arena capacity that survives to the next turn.

- exact because: scratch and arena are buffers, not values; their sizes change no arithmetic. The only risk is a prefill command that no longer fits, which is bounded by `slotLimitedPrefillRows` (`RuntimeArenas.hpp:110-120`) with the shipped `SPLASH_PREFILL_SLOT_MARGIN=8` (`splash-chat:53`); revalidate that bound before claiming exactness.

- memory delta: −129 MB prefill scratch at **peak** → +129 MB arena (~64 slots). Steady footprint: 0 net — FACTS says scratch is per-command (peak only) and D06 measured resting footprint unchanged (10.69→10.65 GB, noise). Under the 10.7 GB process cap this idea has nowhere to put the freed bytes at steady state; it only becomes useful if the cap is lifted (a waiver the user has repeatedly refused).

- gain arithmetic: if the +64 slots did land, +0.69 pp hit ⇒ 81.85→80.88 ms/token ⇒ **+0.17 tok/s, DERIVED** (same method as Idea 1). Realistic value at the current cap: **0**.

- dead-list check: D06 (72 T08: "lend INERT … Runtime.cpp:4011-4013 skips growExpertArena whenever slotsLent()!=0") and D23 (72 T04: +0.39 inside spread, cache grow→shrinks each turn, WAIVER not default). Changed condition named above (kill lend + no override so no shrink-before-prefill), but FACTS §Frame caps the whole family well below the 12.2 tok/s that must be added, so success is still not a 2× path.

- cheapest offline test: static audit of `Runtime.cpp:683-694, 808-840, 4005-4014` with the shipped flag set to confirm which branch wins; if lend still captures the bytes, KILL before any live test. No model, no build.

- confidence: low — the trim exists but the steady-state ledger leaves no room under the hard cap, so the predicted gain is zero today.
