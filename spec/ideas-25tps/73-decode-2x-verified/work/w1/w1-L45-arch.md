# w1-L45-arch — lens L45 (compute-for-bytes), stance: archaeologist

Read in full: WORKER-RULES.md, LENSES.md, FACTS.md, spec.md; dead lists
(`spec/ideas-25tps/README.md`, `67-decode-2x/spec.md` + `discussion/02-log.txt,03-log.txt`,
`70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`, `72-sixteen-live-tests/tasks.md`,
`work/w0/w0-F8a-b.md`, `F8b-a/b/c.md`, `F8c-c.md`, `F8e-a/c.md`). Sibling reports
`w1-L45-{lite,inte,phys,cont}.md` read for de-dup only. Source read-only in
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` at HEAD dfcca31; shipped wrapper
`~/.kaplumba/bin/splash-chat`. No model run, no build, no edits outside this file.

## Archaeology: every compute-for-bytes mechanism in the shipped source

"Compute-for-bytes" = spend GPU/CPU work to avoid an SSD/DRAM read. I inventoried every such
mechanism I could find, including half-built flags and 15 GB-era tunings. Each row says what it
would do at the 10.7 GB config.

| # | Mechanism (flag, shipped default) | Source | What it trades | Verdict at 10.7 GB |
|---|---|---|---|---|
| 1 | **1-layer lookahead partial + reuse-down** — while layer L's misses load, the GPU pushes L's resident-only output through L+1's mixers/router; the predicted routes steer read-ahead. The engine's only real compute-for-SSD-bytes trade. | `ExpertLookahead.hpp:3-8,49-58,107-126`; `splash-chat:39-40` ON; depth 1 default (`:26-36`), rows 8 (`:63-74`) | GPU ALU → fewer useless prefetch bytes | **Tuned at 15 GB**: `router` chain chosen over `full` at 15.7 vs 14.6 tok/s, `full` reads "~20 MB/token more" (`ExpertLookahead.hpp:120-126`, MEASURED at 15 GB). At 10.7 GB hit is only 52.0% and unused prefetch 80.78 GB = 12.4% of all reads (FACTS:13,14) — so it is the *right* kind of lever, but retuning it is already owned by `w1-L39-arch.md` / `w1-L40-arch.md`, and prefetch-byte cuts are empirically null (72 D30: hit +5 pt, tok/s flat, FACTS:25). Depth>1 dead: 12.25 vs 13.37 tok/s, +11 MB/token (`67-decode-2x/discussion/03-log.txt:126`; FACTS:116). Not re-proposed. |
| 2 | **Mandatory staging→arena GPU repack** — every read byte is dequantised/tile-scattered by the GPU; the only place a byte-saving decode could be made "free". | `FACTS.md:85,43` (repack 2.59 ms/cycle @15 GB); `gguf_repack.metal` per `w1-L45-inte.md:20-25`; no format is a layout identity (`67-decode-2x/discussion/02-log.txt:162`) | GPU ALU → (potentially) fewer SSD bytes | Only exact route to expert-byte reduction, but measured headroom is 3.9% zstd / 3.5% xz / ~7.83 bits/byte (`w0-F8b-a.md:18`; `67-decode-2x/discussion/02-log.txt:332`), lossless split scale/code 3.23–10.42% (`w0-F8e-a.md:37`), and Apple Compression c=1.0091x / "ratio effectively unity" (`67-decode-2x/discussion/02-log.txt:355-359`). **Forbidden outright** by spec.md:16 ("no change to quantisation or compression format"). Bounded by `w1-L45-inte.md` Idea 1 / `w1-L45-cont.md:38-70`; not re-proposed. |
| 3 | **Resident-only MoE error probe** — computes the missing routes' local contribution and its norm while the target still computes every expert; explicitly diagnostic, "no value here is fed back to inference". | `runtime/ops/MoeResidentError.hpp:2-3,18-83`; `MoE.cpp:418,534-560` | GPU ALU → error estimate, currently zero bytes | Feeding it back = expert skipping / self-draft phase 2 (non-exact, killed: `README.md:9`, `w0-F8e-a.md:16`, spec.md:28). As a prefetch signal it duplicates dead prediction (05/09/11/…/D30). **Dead.** |
| 4 | **Packed merge (3 projection reads → 1 preadv)** — half-built, shipped OFF. | `PackedMerge.hpp:11-21,44-82`; `ExpertStore.cpp:1752-1753` | 1 syscall instead of 3, +padding bytes | **KILL MEASURED at target config**: ABAB 11.95/11.52 vs control 12.09–12.34 tok/s (`w0-F8c-c.md:41`), −27% / −35% sampled (`w0-F8b-c.md:23`, `w0-F8e-c.md:175`); merged path 1,588 MB/s = 0.73× contiguous (`w0-F8c-c.md:66`). **Dead.** |
| 5 | **Piece-wise speculative reads with demand cancellation** — half-built, shipped OFF. | `PackedMerge.hpp:23-42`; `ExpertStore.cpp:1762-1772,2011-2018` | cancel speculative bytes → fewer reads | Bytes fell, speed fell: default 14.55 → 13.83 tok/s (−5%, −16–19% bytes) and 13.49 (−7%) (`w0-F8e-c.md:174`); demand pieces 14.3/14.3/14.0 (`w0-F8e-c.md:173`). This is the R2 page-cache null in action. **Dead.** |
| 6 | **Checkpoint replay / write-behind** — recompute a state/KV restore point from tokens instead of reading a spilled tier ("a shorter one recomputes in less time than its state takes to write"). `SPLASH_IDLE_REPLAY=1` shipped ON. | `Engine.hpp:130-143`; `WriteBehind.hpp:23-36`; `main.mm:220-236`; `splash-chat:37` | idle GPU → fewer KV/state SSD reads | At 10.7 GB there is **nothing to avoid**: `kv_spill.pages.spilled=0`, `kv_spill.restores.*.samples=0` in BASE_1/result.json (grep-verified), KV resident 0.109 GB (FACTS:58). **Zero byte lever.** |
| 7 | **Keep-lane state reuse across turns** — retain GDN cell/draft rings so the next turn need not restore state. `SPLASH_KEEP_LANE=1` shipped ON. | `Engine.hpp:98-104`; `splash-chat:37` | RAM retained → no restore read | State fixed 0.276 + 0.119 GB (FACTS:57), already shipped, zero steady-state SSD bytes to trade. **Not a lever.** |
| 8 | **PLE n-gram row streaming** — read embedding rows from SSD instead of holding the 26.8 GiB table. | `StreamedEmbedding.hpp:4-8`; `GgufImage.hpp:177-183`; FACTS:71 (24 MiB row cache) | SSD bytes → RAM saved (opposite direction) | Sum of the five `streamed_table.read_bytes` counters in BASE_1/result.json = 4,731,960 B over 1,377 output tokens → **3.44 KB/token = 0.00073%** of 472.6 MB/token (DERIVED, grep-verified). **Negligible.** |
| 9 | **Staged norm (threadgroup register staging)** — load a row once into threadgroup and reuse, instead of `norm_rms`'s two device reads; 1.3–2.6× faster on dependent chains. Shipped where rows ≤ threshold. | `normalization.metal:111-120`; `Normalization.cpp:29-33` | extra register/threadgroup use → fewer device reads | Bit-identical (same `rms_inverse`, §111-118) but operates on activation rows, not expert bytes; at most a fraction of the 41.03 ms/cycle GPU ledger (FACTS:43). No SSD-byte effect. **Not a 2x lever.** |
| 10 | **`SPLASH_SPLIT_INVARIANT`** — forces identical results when work is split/reordered. ON when typeahead is on (`splash-chat:62-64`). | `RuntimeArenas.cpp:18`; `Linear.cpp:189`; `LinearGguf.cpp:377,594` | compute/order discipline → exactness, not bytes | An *enabler* for any future per-arrival recompute (row 2 paired with overlap), not a byte reduction itself. No standalone gain. |

## Bound: what L45 could give at 10.7 GB

Frame from FACTS:131-134 (`wall_cycle = G + B(1−f)/R`, G = 32.73 ms, R = 4.84 GB/s,
f = 0.301; B = 472.6 MB/token × τ 2.055 = 971 MB/cycle → SSD term 140.3 ms, sum 173.0 vs
168.2 ms MEASURED, FACTS:15 — within 3%).

- 24.4 tok/s at τ 2.055 ⇒ 2.055/24.4 = **84.22 ms/cycle** (DERIVED).
- SSD term must fall to 84.22 − 32.73 = 51.49 ms ⇒ B′ = 51.49 × 4.84/0.699 = **356 MB/cycle**.
- Cut required = 1 − 356/971 = **63.3% of all read bytes at zero added compute** (DERIVED; agrees with
  `w1-L45-cont.md:8-14`, `w1-L45-lite.md:34`). Each extra ms of recompute raises the needed cut to
  0.633 + ΔG/140.2.
- Measured exact-lossless headroom on these bytes: 0.9% (Apple c=1.0091x), 3.9% (zstd),
  3.23–10.42% (split scale/code) — **6× to 70× short**, and spec.md:16 forbids the format change at all.
- Even in the best stacked frame (h=1 + 6.69 GB/s − 12.4% unused prefetch = 23.1 tok/s,
  FACTS:142): 2.055/23.1 = 88.96 ms, need −4.74 ms; SSD term there ≈ 88.9 ms, so a further
  **5.3% byte cut** would close the last 1.3 tok/s (DERIVED; same as `w1-L45-inte.md:35-38`).
  That cut is inside the measured 10.42% best case only if a compression-format waiver is granted
  *and* the field-wise decoder adds ≤ ~2× repack's 2.59 ms/cycle.

## Verdict: 0 idea records

No idea record survives the lens gates, for three independent reasons:

1. **Magnitude** — L45's only byte lever is expert recoding; 63.3% is needed, ≤10.42% is measured.
2. **Rule** — spec.md:16 bars a compression-format change; spec.md:28 bars expert skipping;
   spec.md:38 bars re-proposing the measured-dead rows 4 and 5.
3. **De-duplication** — the two mechanisms with any residual value (lookahead retune, repack decode)
   are already owned by L39/L40 and L45-inte/cont. I add no duplicate record.

**The only conceivable survivor, recorded here for the coordinator but NOT as a funded idea:**
decode field-wise losslessly-coded expert bytes inside the existing `gguf_repack_group`, as a
*last-mile* ≥5.3% byte cut after the h/R/prefetch levers land. exact because the decoder reproduces
each native 110-byte block bit-for-bit before the unchanged repack (needs a round-trip unit test);
memory delta 0 GB footprint, 0 GB Cached Files, one offline recoded SSD file; gain arithmetic and
dead-list check as in the paragraph above; cheapest test = Shannon entropy + bit-identical decoder
on a 100 MB expert sample (kill if field-wise gain < 5.3% or decode ALU > 2× repack). **Confidence:
low** — it needs a spec.md:16 waiver and beats the best measured lossless ratio by ~2×.
It is NOT proposed because the rule forbids it and the standalone gain is ≈0.

**Cheapest whole-lens falsification (offline, no model):** on a 100 MB sample of the on-disk expert
shard compute field-wise entropy of IQ3_S grid indices/signs/scales and require a bit-identical
decode shrinking ≥63.3%. Already answered on disk: ~7.83 bits/byte and c=1.0091x
(`67-decode-2x/discussion/02-log.txt:332,355-359`) fail by 6–70×. L45 is killed by data already present.

**Confidence: high** that L45 alone cannot reach 24.4 (bound is DERIVED from FACTS, available cut
is MEASURED); **low** that even the conditional last-mile survives the format rule.
Recommend the coordinator spend kill/stack budget on overlap (L17/L20/L23) and capacity (L01/L02),
not here.
