# L43 Memory reshuffle 2 (KV/GDN state, lane state, PLE, lm_head) — stance: physicist (w1-L43-phys)

## Bounds first — the answer to "what can this lens give"

The only causal chain from this lens to speed is:
free bytes from a non-arena component → add expert-arena slots → hit rate `h` ↑ → read MB/token ↓ → wall/token ↓.
No other pathway exists; none of these four components is a compute bottleneck (all use <2 ms/cycle of GPU;
@15 GB ledger `FACTS.md:40-48`). So the whole lens is bounded by (a) how many bytes are actually movable and
(b) the measured hit-rate-vs-capacity slope and the calibrated speed relation.

**Calibration constants (all from FACTS.md, MEASURED / DERIVED):**
- BASE: 472.6 MB/token, h = 52.0%, 409 routed/token, avg read 2.405 MB, wall 81.85 ms/token,
  12.19 tok/s, τ = 2.055 (`FACTS.md:13-16,64-70`).
- Speed relation (flags-ON): wall/token = 14.76 + 0.142·MB/token (`FACTS.md:19-24`); write
  MB/token = 409·(1−h)·2.405 (check: 409·0.48·2.405 = 472.1 ✔).
- Cache curve @2362 slots, offline sim validated by LRU@4464 = 74.2% = live 15 GB hit:
  2362→53.0%, 3000→59.8%, 4000→70.6%, 4464→74.2%, 6000→82.6%
  (`69-ten-gb-no-loss/implementation_notes.md:127-141`). Local slope
  **0.0107 hit-pp/slot ≈ 5.1 pp/GB** (DERIVED; slot = 2.006 MiB, `FACTS.md:53`).
- 24.4 tok/s needs ≤185 MB/token (base-overlap) to ≤499 (best-case overlap) — `FACTS.md:31-38,144-147`.

**What 2x would require from capacity alone (DERIVED):** cutting 472.6→185 MB/token is −287.6 MB/token.
One hit point saves 409·0.01·2.405 = 9.84 MB/token, so this is **+29.2 hit points**, i.e. h 52%→81%.
The curve reaches 81% only at ≈5,800–6,000 slots — **+3.6 GB of arena**, a 2.5× cache. No movable pool of
that size exists anywhere in the ledger (`FACTS.md:50-62`). This is the same conclusion as the Belady bound:
even perfect replacement at 2362 slots gives only 74.2% ≈ 254 MB/token ≈ 19.7 tok/s (`FACTS.md:36-38`).

**Air-tight upper bound for L43 (DERIVED, deliberately absurd):** even converting the *entire* non-arena
footprint (10.60 − 4.969 = **5.63 GB**, all components `FACTS.md:50-62`) into expert slots gives
+5.63e9/2.103e6 = +2,677 slots → 5,039 slots → h ≈ 78% (extrapolating the 4000→4464 slope) →
MB/token ≈ 210 → wall ≈ 44.5 ms → **≈22 tok/s**. That move is physically impossible (it deletes the
weights, drafter and state the model needs every token), yet it still misses 24.4. **The lens cannot
reach 2x by arithmetic, even with an impossible donation.**

**Generous realisable bound (DERIVED, includes two blocked/feature-lossy items):** strictly exact movable
bytes = **0**. Adding both 0.125 GB int8 drafter codebook (quantisation change — forbidden:
`WORKER-RULES.md:4`, `spec.md:29`; sampled exactness unproven) and 0.119 GB state-staging (feature loss:
`FACTS.md:62`) = 0.244 GB → +116 slots → h 52.0→53.24% → MB 472.1→460.0 → wall 80.1 ms →
**12.19→12.49 tok/s (+2.2%)**, inside the ±0.2–1.0 spread. Not a path.

## Component-by-component (L43's four items) — why each has zero exact lever

1. **KV resident, 0.109 GB, already elastic/context-sized** (`FACTS.md:58`). The engine already sizes the
   KV budget dynamically and has an SSD spill tier for pages past the window —
   `wt-59-t4i/runtime/engine/MemoryPlan.cpp:600-617` ("elastic state/KV budget", "resident KV", "KV on the
   SSD cache"). The test contexts are short (384/384/225/384 output, `FACTS.md:12`), so the resident KV is
   already near its floor. Shrinking it further only pushes pages to SSD → *adds* bytes/token. No lever.
   (KV-budget growth as a speed idea was already killed: `ideas-25tps/README.md:20` "elastic-kv-budget
   +300 MB slots → +0.9 pt only".)
2. **GDN/lane state 0.276 GB + staging 0.119 GB** (`FACTS.md:57`). Fixed-size per layer, independent of
   context; already **one decode lane** (`72-sixteen-live-tests/tasks.md:26-29`, D05 KILL: arena fixed at
   2362 slots for 1/2/4 lanes, zero reclaim). Removing staging drops the SSD state tier = feature loss;
   D04/D06 show −449 MB right-sizing gives footprint 10.69→10.65 GB (noise), D06 KILL
   (`72 tasks.md:34-37`; `FACTS.md:62`). No exact lever.
3. **PLE, 26.8 GiB table with 24 MiB row cache, 0.07 GB resident** (`FACTS.md:71,55`). PLE rows are
   n-gram-hash lookups of the last 2–3 tokens (`wt-59-t4i/runtime/metal/abi/NgramEmbedding.h:3-8,37-43`),
   i.e. effectively random, one-shot per token — no temporal reuse for a bigger cache to capture, and the
   26.8 GiB table cannot fit in the 10.7 GB budget. Row fetch is already streamed. No lever.
4. **lm_head, 0.53 GB Q6_K** (`FACTS.md:55`). Used on every token for the final projection; evicting it to
   SSD adds 0.53 GB/token ≈ 3× the entire 185 MB/token target. Format is already Q6_K (no lossless shrink).
   No lever.

## Ideas

Zero idea records. There is no exact, on-budget reallocation of any of these four components that frees
even 0.5 GB, and the physics bound above (≈22 tok/s for an impossible full donation) rules the lens out
of 24.4 regardless of implementation. The only footprint-neutral micro-move — reclaim the 113–119 MB
state-staging buffer into ~56 arena slots — is (a) already recorded in full by `w1-L02-phys.md` and (b)
user-parked as a feature loss (`FACTS.md:62`; `48-harvest-buffers-into-slots/implementation_notes.md:58`);
its DERIVED gain is +0.07…+0.14 tok/s, two orders of magnitude short of the 288 MB/token cut needed.

## Dead-list check

Closest kills: D04/D05/D06 (`72-sixteen-live-tests/tasks.md:26-37`, `work/w0/w0-F8d-a.md:8-10`), D22
(dynamic arena grows only at the forbidden 15 GB config, `SIXTY_SHORTLIST.md:106-110`), D23 (+0.39 inside
spread, `FACTS.md:26`), spec 43 int8 drafter codebook (footprint win only, tg/s −1.5% noise,
`w0-F8b-b.md:7`), "elastic-kv-budget" (`ideas-25tps/README.md:20`). No changed condition at 10.7 GB
invalidates any kill — the arena is *closer* to the capacity cliff (2362 vs 4187 slots,
`69 notes:143-145`), so freeing a few dozen slots is worth less now than when the kills were made.

## Verdict to coordinator

L43 is bounded out: ≤+2.2% (12.49 tok/s) for the generous movable set, ≤22 tok/s for an impossible full
non-arena donation, vs 24.4 required. Spend effort on per-byte lenses (L03/L04/L10–L16) and
overlap/rate (L17–L24, the `frame.py` h and R levers), not on KV/state/PLE/lm_head sizing.
