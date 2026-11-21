# L03 Lossless compaction of experts IN RAM — stance: archaeologist (w1-L03-arch)

Verdict: **0 surviving ideas.** I searched the shipped engine tree
(`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`, md5-identical to the running binary per FACTS:11)
and `splash-exact` for L03 mechanisms that are half-built, flag-gated off, or tuned for 15 GB.
I found four concrete items (§1). None changes the L03 physics result: the only half-built
in-RAM compaction (spec-70 IQ3_S scale-demux) has no verifier on disk and caps at ~2–4% of
shard bytes, while the rest are SSD read-path or 15 GB slot-allocation mechanisms that do not
touch in-RAM expert bytes. All gain arithmetic below uses FACTS numbers and cited source lines;
labels MEASURED / DERIVED / GUESS per WORKER-RULES §6.

## 1. Archaeology — what exists in the source

**A1. The repack is the *only* in-RAM expert representation, and it EXPANDS IQ3_S (built, always on).**
- `gguf_repack.metal:224-240` (`moe_expert_load`) repacks native GGUF rows into MDGG0001 planes
  on every expert load; there is no alternate "native-bytes-in-arena" path (`grep moe_expert_load`:
  sole call site `MoE.cpp:708`). `QuantFormat.h:3-10` defines the planes.
- IQ3_S: `QuantFormat.h:157` = `{21, 256, 110, 16, 0, 2, 8, "iq3s"}` → native 110 B / 256 el,
  repack plane0 = 16 B per 32-el group + meta 2 B / 256 el = **130 B / 256 el**, i.e.
  +18.2% expansion (DERIVED: 8×16+2=130 vs 110). Per gate/up matrix: 6400 blocks ×110 =
  704,000 B native → 51,200 groups×16 + 6,400×2 = **832,000 B** in the arena (DERIVED,
  `GgufImageLayout.hpp:69-79`).
- The expansion is *bit slack*, not data: `QuantFormat.h:32-34` and `gguf_repack.metal:195-208`
  pack 30 real bits into each 32-bit word (grid 8+8, signs 8, ninth bits 2, scale 4). 4 words
  hold 108 real bits (spec 70 `SHORTLIST.md:203`), so the true lossless floor is ~13.5 B/group
  vs 16 shipped → 2.5 B/group of headroom. This is a genuine half-built compaction opportunity
  in the live format, not a new quantization.

**A2. A fix was started and abandoned: spec-70 "IQ3_S scale-demultiplex" (half-built, unverified).**
- `70-sixteen-at-10gb/ideas/EXTREME_LOG.md:42`: "IQ3_S scale-demultiplex (−7..−21% bytes,
  byte-check TEST RUNNING as v17)".
- `SHORTLIST.md:198-205` REJECTS the related scale de-dup: copies 100% identical
  (609,792/609,792), but whole-shard reduction only **2.56% MEASURED**; "4.10% even with the
  proposed 16→12 B/group repack — which is bit-infeasible (4 words hold 108 real bits, 12 B =
  96 bits; true ceiling ~13.5 B/group). Only 14.1% of the shard is IQ3_S (IQ4_NL 35.9%,
  IQ3_XXS 21.3%, IQ2_S 21.0%). On disk GGUF already stores one scale nibble/group → SSD read
  path sees 0%".
- **v17 byte-check is NOT FOUND on disk** (`find . -path '*verify70*'` returns nothing;
  only the pointer at `SHORTLIST.md:205`). The verifier that rejected dedup is v18, which is
  present. So the one result that could revive demux is unavailable, not newly passing —
  same conclusion as w1-L03-phys §1B/§3.

**A3. Per-layer slot table tuned for 15 GB, flag-gated off (irrelevant at 10.7 GB).**
- `ExpertStore.cpp:420-430`: `SPLASH_EXPERT_SLOTS_BY_LAYER=optimal` returns a 48-int table
  summing to **4187 slots** (DERIVED, python sum), commented "matches 9200M budget with 8359 MiB
  arena" — unambiguously a 15 GB configuration.
- At 10.7 GB the arena is 4738 MiB / 2362 slots (FACTS:53), so using this table needs ×0.5641
  rescaling (DERIVED). The shipped config does not set the flag (`splash-chat:26-46`): it uses
  the shared pool, which beat per-block 53.0% vs 48.2% hit (FACTS:93). A rescaled per-layer pool
  is a slot-allocation change (L44), adds no bytes, and starts from a measured-worse policy.

**A4. Other flag-gated mechanisms checked and excluded from L03.**
- `SPLASH_EXPERT_PACKED` / `SPLASH_PACKED_MERGE` (`ExpertStore.cpp:303-307`,
  `PackedMerge.hpp:11-21,44-57`): adjacent *native* bytes on SSD and merged reads — changes
  read size, never the arena representation. Already shipped ON for the packed file; merge OFF
  and irrelevant to in-RAM bytes.
- `SPLASH_DEMAND_PIECE_BYTES` / `SPLASH_SPEC_PIECE_BYTES` (`ExpertStore.cpp:1762-1770`): read
  piece limits (SSD path, L31). `SPLASH_ARENA_LEGACY` (`RuntimeArenas.hpp:34-39`): restores
  pre-trim scratch sizing — would *grow* footprint, not shrink it. `SPLASH_MOE_WIDE_EXPERT_SLOTS`
  (`MoE.h:16-17`): routing width fixed at 512 by the model. `SPLASH_EXPERT_SLOTS_BY_LAYOUT`
  (`ExpertStore.cpp:397-418`): fixed per-layout counts, default is the planner's binary search —
  no compaction. `grep` over both trees found no other format/compaction flag.

## 2. Idea records

**0 surviving ideas** (LENSES.md:19). The one archaeologically novel candidate is shown below
in the prescribed format but is **REJECTED**, so the coordinator can see the full arithmetic
rather than a bare zero.

### CANDIDATE (REJECTED) — fuse the 16→13.5 B IQ3_S repack into `moe_expert_load`
- lens / stance: L03 / archaeologist (A1+A2 above).
- mechanism: Change `gguf_repack.metal:195-208` `GGUF_FMT_IQ3S` to write a 13.5–14 B/group plane0
  (108 real bits packed across 7 bytes + a 4-bit-per-group scale word) instead of the current
  16 B 4-word layout, and change `quant_formats.h:233-245` `FmtIQ3S` chunk decode to match. The
  v17 byte-check from spec 70 would first have to prove bitwise round-trip on an expert shard.
  No flag exists today (half-built, never shipped).
- exact because: It is a bijection on the same 108-bit field values (grid, signs, ninth bits,
  scale, fp16 d) — same dequant math, same `kIQ3SGrid`, same scale formula (`QuantFormat.h:234`).
  Greedy tokens and the sampled distribution are unchanged if and only if the byte-check passes.
- memory delta: ~−2.5 B/group in IQ3_S plane0 → ~−2–4% whole-shard bytes (MEASURED 2.56% dedup /
  4.10% infeasible-16→12 ceiling, `SHORTLIST.md:203`); allows ~+2–4% slots at constant 4738 MiB
  arena. Total stays ≤10.7 GB. Other formats (IQ4_NL 35.9%, IQ3_XXS 21.3%, IQ2_S 21.0% of shard)
  are untouched.
- gain arithmetic: +2.17% slots (DERIVED: 14.1%×15.625%×0.985) → 2362×1.0217 = 2413 slots;
  LRU curve slope 0.01066 pt/hit per slot near 2362 (L03-phys §2, from 2362→3000 = 53.0→59.8%)
  → +0.54 pt hit → h 53.54% (DERIVED); MB/token = 409×0.4646×2.405 = 457.2 (−15.4);
  wall = 14.76+0.142×457.2 = 79.68 ms → **12.55 tok/s = +0.36 (+2.9%)** before decode tax.
  D30 null (FACTS:25,114: hit +5 pt, MB flat, tok/s flat) means the +0.54 pt does not pay, so
  effective ≈ 0; a decoder touched on all 409 routed/token while bytes fall only on ~196
  misses/token adds a GUESS +2–4 ms/token (w1-L03-phys §2D) → net negative. Far below the 59%
  compaction the byte bar needs (L03-phys §1A).
- dead-list check: closest is spec-70 "IQ3_S scale de-duplication / scale-demultiplex"
  (REJECTED 2.56%, PARTIAL-unverified −7..−21%, `SHORTLIST.md:198-205`, `EXTREME_LOG.md:42`);
  also zstd/KQuant (`README.md:28`, F8a-a:37-38). **Changed condition since the kill: none** —
  box, model, arena and format identical, and the v17 verifier is missing rather than passing.
  Resubmitting without the byte-check is a re-proposal of a killed idea.
- cheapest offline test: (1) recover or rewrite the v17 byte-check — bitwise round-trip on a
  saved expert shard, `quant_formats.h:233-245` decode vs current, with a one-nibble sabotage that
  must fail; (2) if it passes, replay `routes.jsonl` at N=2362 vs N=2413 with the same LRU to
  confirm the +0.54 pt; kill unless v17 exists and N'≥5765 (L03-phys §1A). No model, no build,
  <20 min.
- confidence: **low that it survives** — high on the ≤4% byte ceiling and the D30 null, low on
  any tok/s payoff, and the enabling verifier is NOT FOUND.

## 3. Note to coordinator
- spec.md:16 forbids "any change to quantisation or compression format". A 16→13.5 B *bit
  repacking* of the same fields is arguably not a format change, but it is a user decision
  (already flagged by w1-L03-phys §Rule note). It is moot at ≤4% and net-negative after the
  decode tax.
- Do not fund L03. Spend the kill budget on L04 (bytes per miss) and L10–L16 (tokens per byte);
  this lens's only lever — more slots from smaller in-RAM experts — is both capped at ~4% and
  already known not to pay at this config (D30).
