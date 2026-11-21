# L02 Memory reshuffle — stance: physicist (w1-L02-phys)

## Bounds first (the answer to "what can this lens give")

**What is movable, and how little it is.** The 10.7 GB ledger has 4.969 GB arena / 2362 slots; everything else is
fixed except two items, and both are blocked: drafter codebook int8 −0.125 GB (a quantisation change, forbidden by
WORKER-RULES §4 and spec.md:29; sampled exactness unproven) and GDN/speed-state staging −0.119 GB (removable only
by dropping the SSD state tier — user previously parked this, see below). D04/D05/D06 recovered ~0 bytes
(`work/w0/w0-F8d-a.md:8-10`; 72 `tasks.md:26-37`), KV growth is dead (ideas-25tps README.md:20), and D22's
dynamic arena growth only helps at the forbidden +4 GB 15 GB config (`SIXTY_SHORTLIST.md:106-110`).

**Hard ceiling of the lens, DERIVED from cited measurements.**
- Cache curve @2362 slots (offline sim, validated by LRU@4464 = 74.2% = live 15 GB hit): 2362→53.0%,
  3000→59.8%, 4000→70.6% (69 `implementation_notes.md:127-145`) ⇒ local slope **0.0107 pp hit/slot ≈ 5.1 pp/GB**.
  Live spec-48 @15 GB agrees: +58 slots (+0.116 GB) gave kept +0.5 pt (`spec/ideas-25tps/48…/implementation_notes.md:46-53`).
- Speed relation: wall/token = 14.76 + 0.142·MB, MB/token = 409·(1−h)·2.405 (FACTS.md:19-24, :31-38, :64-70).
- **Generous upper bound (both movable items, 0.244 GB → +116 slots → 2478 slots, h 0.52→0.5324):**
  MB/token 472.1→460.0 (−12.1), wall 81.85→80.08 ms, **12.22→12.49 tok/s = +0.27 (+2.2%)**.
- **Absolute bound even if every non-arena, non-dense byte were donated** (staging 0.220 + drafter 0.523 +
  state 0.395 + KV 0.109 + residual 0.375 = 1.622 GB → ~3133 slots, h ≈61.2%, MB ≈381,
  wall ≈68.9 ms): **≈14.5 tok/s** (DERIVED; and this over-generously ignores that deleting the drafter drops τ
  from 2.055 to ~1, which would make it far slower). **14.5 < 24.4: the lens cannot reach 2x by arithmetic.**

Needed for 2x is ≤185 MB/token (FACTS.md:33). The whole movable pool is 0.244 GB of arena, i.e. ~12 MB/token
of read reduction against a 472→185 MB gap. Memory reshuffle is a stackable ~1–2% at best, not a path.

---

### IDEA Reclaim only the 113–119 MB state-staging buffer into ~56 arena slots (exactness conditional; previously parked by user)
- lens / stance: L02 memory reshuffle / physicist — the only movable MB that exists as a real allocation at all.
- mechanism: The T0 allocation inventory found exactly one non-idle-but-removable buffer: `qwen-state-staging`
  113.2 MB (`QwenState.cpp:267`), present only when the SSD GDN/prefix-state tier is on; `--max-cache-disk 0`
  removes it with no engine change (`spec/ideas-25tps/48-harvest-buffers-into-slots/implementation_notes.md:6-14`).
  At 10.7 GB FACTS lists the same item as 0.119 GB (FACTS.md:56-62). Add its bytes to the shared arena via the
  existing dynamic-slot path (roughly 56 extra slots, 2362→~2419). Do NOT touch staging (needed: one decode load
  with >4 rows would take 2 SSD rounds, `48…:7`), prefill scratch (peak-only, `48…:12`), or the int8 codebook
  (quantisation change, forbidden).
- exact because: The SSD state tier is a *cache*, not state itself — KEEP_LANE in-memory resume is unaffected and
  16K-context KV stays resident (`48…:11`). Output stays identical only if every evicted GDN snapshot is
  recomputed bit-exactly from the retained prefix, and only if the exactness suite covers lane eviction (it does
  not today). This is **unproven**, and the user has twice declined to disable the feature (`48…:58`, "parked by
  user: leave that"; FACTS.md:62 calls it "feature loss"). Treat exactness as a gate, not an established fact.
- memory delta: −119 MB state staging, +119 MB arena (≈+56 slots). Total phys_footprint unchanged or ~−40 MB
  (live 15 GB measurement: 14.36→14.32 GB steady, `48…:51`). No Cached Files / wired growth.
- gain arithmetic: DERIVED. 119e6 B / 2.103 MB/slot = 56.6 slots; ×0.0107 pp/slot = +0.60 pp hit
  (52.0→52.6%); MB/token 472.1→465.3 (−6.8) ⇒ wall −0.97 ms ⇒ 12.22→12.36 tok/s (**+0.14, +1.2%**). Using the
  measured flags-off local slope −29.9 MB/GB near 4950M (`work/w0/w0-F4-a.md:5-10`; 4950→6000M: 450.9→419.5
  MB/tok) gives only −3.6 MB ⇒ **+0.07 tok/s**. Range **+0.07…+0.14 tok/s**. Do NOT use spec-48's +5.0% tg/s
  (`48…:51-53`) as the gain: it bundles `--max-cache-disk 0` with +58 slots, and +0.5 pt hit alone predicts only
  ~+0.6% tok/s; the residual ~4.4% comes from removing SSD state I/O, a feature loss, not from capacity.
- dead-list check: closest kill is spec-48 T0/T5g itself (`48…:14,46-58`): "no item is truly idle except the
  state-staging 113 MB (only by dropping the SSD cache tier)", and arm C was parked by the user. Also D04
  (`F8d-a.md:8`), D05/D06 (`F8d-a.md:9-10`), D23 (`F8d-a.md:27`, +0.39 inside spread, peak +1.8 GB), D22
  (`F8d-a.md:26`). **No changed condition exists**: the 10.7 GB arena is even closer to the capacity cliff
  (2362 slots vs 4187, 69 notes:143-145), so nothing since the kill improves the case.
- cheapest offline test: (1) From `69…/t3/oracle/routes.jsonl`, replay hits at 2362 and 2418 slots with the same
  `(block,expert)` key / LRU used in `bench/analyze_routes.py` (69 notes:123-134) — expect ~+0.6 pt and kill the
  idea if the measured curve at 2362→2418 is <+0.3 pt. (2) Static source check in `wt-59-t4i`: prove that every
  path reading a lost GDN snapshot recomputes from a retained prefix with the same kernel; any path that would
  read SSD state and get a miss -> kill on exactness. No model load, no build.
- confidence: **low** — physically realisable and footprint-neutral, but the bytes are two orders of magnitude
  short of the 185 MB/token target, and the only live evidence for the move is confounded and user-parked.

## Verdict to coordinator
Zero ideas from L02 contribute materially to 24.4. Best generous case +0.27 tok/s (≈12.5 total); absolute
capacity bound ≈14.5 tok/s. The lens is exhausted: the only movable allocation is a user-parked feature loss.
Optimise the bytes-per-hit or tokens-per-byte lenses instead (L03/L04/L05/L10–L16), not arena size.
