# w1-L03-cont — L03 (lossless compaction of experts IN RAM), stance: contrarian

**Verdict: 0 ideas.** I attack the frame rather than propose a variant. L03 is pitched as "recoding IQ3_S fields
so more slots fit in the 4.969 GB arena" (LENSES.md:39). The frame has three hidden premises, and the
contrarian result is that **all three fail before any gain arithmetic**:

1. The named format may not be in the cache at all (§1).
2. Even a *physically impossible* 50% lossless shrink gives ≈20.1 tok/s at the real replacement policy (§2).
3. The inverse decode is charged on the 52% of routed accesses that have **no SSD read window to hide in**,
   on a GPU already at ~95% of its ceiling (§3).

All gain arithmetic uses FACTS.md numbers plus explicitly cited on-disk measurements; labels per WORKER-RULES §6.

---

## §1 — The angle everyone missed: L03 is named after a format the shipped experts may not contain

- **MEASURED** (`64-radical-prefill-tests/x1-report.md:3`, assay of the model `splash-chat` selects per
  `~/.kaplumba/bin/splash-chat:20`, 1.61 GB sampled from every fourth layer): routed-expert tensor headers are
  **IQ4_NL 18,402,508,800 B (62.9%), IQ3_XXS 10,918,297,600 B (37.3%), IQ2_S 537,395,200 B (1.84%)** —
  **zero IQ3_S tensors**. `evidence/x1/tensor_selection.csv` has 0 occurrences of `IQ3_S`; `codecs.csv` codes
  IQ4_NL/IQ3_XXS/IQ2_S only. The "−7..−21% IQ3_S scale-demultiplex" mechanism that every L03 report treats
  as the best hope (`70/EXTREME_LOG.md:42`; w1-L03-arch §A1/A2; w1-L03-phys §1B) has **no addressable bytes in
  this model's routed experts**.
- **Conflict to resolve, not hide:** FACTS.md:69 lists IQ3_S among the formats "per layer". It does not say
  IQ3_S is present in *this* model's routed tensors, and the direct tensor-header assay says it is not. If
  FACTS.md:69 is read as "present", it is wrong for the shipped model. A one-line GGUF header grep settles it.
- Even taking the older shard composition at face value: IQ3_S was only **14.1%** of bytes
  (`70/SHORTLIST.md:203`, MEASURED) and the documented repack slack is 16→13.5 B/group = 15.6% of that
  plane (w1-L03-arch §A1, from `QuantFormat.h:157`, `gguf_repack.metal:195-207`). Whole-arena shrink
  **≤14.1%×15.6% = 2.2%** (DERIVED) → ~+52 slots → +0.55 pt LRU hit (slope 0.01066 pt/slot from
  `69-ten-gb-no-loss/implementation_notes.md:127-134`) → ~8 MB/token → ~1.2 ms/token →
  **≈+0.16 tok/s** (DERIVED via FACTS.md:24) before any decode tax. Book **0**.
- The formats that actually dominate are not the "bit slack" formats: IQ4_NL is 4 bpw packed in 16 B/32
  (`QuantFormat.h:152`), IQ3_XXS is 8+2 B/32 (`QuantFormat.h:159`); neither has a documented lossless
  16→13.5 B repack. Measured order-0 entropy of their grid/code fields is **7.68–7.93 bits/byte**
  (`64/x1-report.md:5`, MEASURED) and whole-shard lossless compression is **c=1.0091x = 0.90%**
  (`64/x1-report.md:7`, MEASURED, 216/216 bitwise round-trips + sabotage caught).

## §2 — The FACTS number that makes 24.4 impossible, and the impossible 2× benchmark

- FACTS.md:33: **≤185 MB/token**. FACTS.md:14-15,70: 472.6 MB/token, 409 routed/token, 196.5 reads/token,
  2.405 MB/read. Required arena hit = `1 − (185/2.405)/409` = **81.19%** (DERIVED; same threshold as
  w1-L03-phys §1).
- LRU curve @2362: 53.0% (FACTS.md:91); @3000: 59.8%; @4000: 70.6%; @6000: 82.6%
  (`69-ten-gb-no-loss/implementation_notes.md:127-134`, pointed to by FACTS.md:90; MEASURED sim). Linear
  in 4000–6000 ⇒ need **5765 slots = 2.441×** today's 2362, i.e. every expert must shrink to 0.410 of its
  slot — **59.0% lossless compaction** (DERIVED). Measured lossless is ≤4% (zstd −19 −long=27 3.9%,
  `47/spec.md:23`; xz 3.5%; Apple shuffle 0.90%); unverified ceiling 21%. **Shortfall 3–15×.**
- **The single decisive number is FACTS.md:36-38**: perfect replacement (Belady) at today's 2362 slots gives
  only 74.2% hit → ~254 MB/token → **19.7 tok/s**. L03 does not change replacement, only capacity. It must
  therefore buy >2× capacity just to enter the conversation.
- Grant the impossible: a **50% lossless shrink** → 4724 slots. LRU hit = 70.6 + 724×0.006 = **74.94%**
  (DERIVED from `69-ten-gb-no-loss/implementation_notes.md:127-134`); MB/token = 409×0.2506×2.405 =
  **246.5**; wall = 14.76+0.142×246.5 = 49.8 ms
  ⇒ **20.1 tok/s** (DERIVED via FACTS.md:20,24). **A physically impossible halving of every expert byte is
  worth about the same as perfect replacement — both land ≈20 tok/s, 4 tok/s short.** That is the frame:
  byte-shrink and oracle-replacement are *substitutes on the same concave hit curve* (w1-L02-inte §Pair),
  and L03 is a byte-shrink lever with ≤2% real addressable bytes.

## §3 — The inverse is unhideable on the majority of accesses

- Routed accesses = 409/token, misses = 196.5/token (FACTS.md:15,14) ⇒ **212.5 hits/token (52.0%) have no
  SSD read window** (DERIVED). L03's inverse runs on *every* arena load, so the "hide it in the read window"
  pairing (w1-L03-inte IDEA 1) can cover at most the 196.5 misses/token, not the 212.5 hits.
- On hits the decode lands on the matvec critical path. MoE kernels are 16.68 ms/cycle @15 GB
  (FACTS.md:43) and decode occupancy is already **~95% of the 203 GB/s ceiling, all wave/SG/register sweeps
  inside noise** (`70/EXTREME_LOG.md:56`, MEASURED). There is no spare ALU/bandwidth to absorb a field-demux.
- The IQ3_S repack itself is a SIMD layout, not generic compression: 4 words/group encode grid bytes,
  signs, ninth bits and scale in fixed bit positions (`QuantFormat.h:32-34`, `gguf_repack.metal:195-207`).
  A 13.5 B/group variable-length pack crosses word boundaries and serialises a kernel that currently emits
  four 32-bit words with 16-bit loads — a GUESS cost, but the direction is certain, and the win it buys
  (§1: ≤2.2% whole-arena) is below one millisecond/token.
- **Frame correction for R6:** L03's only output (more slots) and the page-cache lever f act on the *same*
  SSD term. f=0.301 of read bytes are already served by a free 3.7–3.9 GB page-cache L2 (FACTS.md:17,133)
  that spec.md:32 forbids growing. Do not count an arena-hit gain and an f gain on the same bytes; the
  integrator's "f feedback doubles the byte lever" (w1-L04-cont §3) applies to L04, and applies to L03 in
  the opposite direction — a higher f shrinks the value of the arena's extra slots.

## §4 — Why zero ideas (dead-list check)

- §1: the named format is absent from the shipped routed tensors; the real formats are already ~7.9 bits/byte
  with ≤0.9% measured lossless headroom.
- §2: 59% compaction needed vs ≤4% measured / ≤21% unverified; even 50% gives 20.1 tok/s.
- §3: decode tax on 212.5 hits/token, no free GPU headroom, no read window to hide in.
- **Closest dead ideas:** generic zstd (`ideas-25tps/README.md:28`; FACTS.md:116);
  "byte dedup / lossless compression of experts" — 0.0000% non-zero dups, zstd 3.9%, xz 3.5%, ~7.83
  bits/byte (`47/spec.md:22-23`); "IQ3_S scale de-duplication" REJECTED — 2.56% whole shard, 0% on the
  SSD read path (`70/SHORTLIST.md:198-205`); "lossless slot compression +30–60% if entropy ratio <0.75"
  (`70/EXTREME_LOG.md:42-43`) with measured ratio 0.96–0.99 (`64/x1-report.md:5`), so its precondition fails.
  L06 variable-size slots found 0 realisable gain (w1-L06-phys:43-58). **Changed condition since the kills:
  none** — same box, model, formats, arena and entropy; the one verifier that could revive demux (v17)
  is NOT FOUND on disk (w1-L03-arch §A2), not newly passing. spec.md:38-39 forbids re-proposal without a
  numbered change; there is none.
- **Rule note (coordinator/user decision, not mine):** slot counts are derived from static per-format plane
  sizes (`ExpertStore.cpp:505-519`, `arenaBytes`), so turning compacted bytes into slots *requires* editing
  the format layout table and the GPU kernel ABI. spec.md:16 forbids "any change to quantisation or
  compression format" — a lossless bit-repack is arguably not a format change, but that is a user call.
  Moot at ≤2% addressable bytes.

## §5 — Cheapest premise/kill test (offline, no model, <5 min)

1. `grep` the two selected GGUF shard headers for ffn_* tensor ggml types. **PREMISE KILL if no IQ3_S**
   (the `64/x1-report.md:3` assay already says so) — L03 as defined in LENSES.md:39 then addresses 0 bytes.
2. If any IQ3_S is found, replay `routes.jsonl` at N=2362 and N'=N/(1−c) with the 69 LRU; **KILL unless
   N' ≥ 5765** (§2). Sabotage: set c=0 and assert the two hit curves are identical.
3. Feed c and the measured 7.68–7.93 bits/byte to `model/speed_model.py` at h=0 and h=1/R=6.69; the
   L03-only branch must stay <20.1 tok/s even at c=0.5 (§2). No build, no model load.

**Confidence: high** that L03 contributes 0 to 24.4 — three independent frame failures (absent format,
59%-vs-≤4% byte gap with a 20.1 tok/s impossible ceiling, and an unhideable hit-side decode tax), each
sufficient on its own, with every number cited. **Low** that it merits a stage even as a stackable:
the realistic gain is ≈+0.16 tok/s *before* tax, inside the ±0.2–1.0 tok/s cross-run spread (FACTS.md:12).
