# L37 — reference engines on disk, stance = physicist

**Verdict: 0 idea records.** The lens has a hard ceiling of **14.7 tok/s from overlap alone**, **20.3 tok/s** if the SSD-rate lever is also maxed, and **23.1 tok/s** if the unused-prefetch byte cut is borrowed from another lens. All three are below 24.4 (FACTS.md:31-38, :128-147). Every exact technique the reference engines actually use is either already shipped in `wt-59-t4i` or on the dead list. Details below so the coordinator can spend kill agents elsewhere.

## 1. The bound (DERIVED from FACTS numbers only)

Frame (FACTS.md:128-132): `wall_cycle = G + B·(1−f)/R`, `G = 32.73 ms/cycle`, `R = 4.84 GB/s`, `f = 0.301`, `B = 971 MB/cycle`, `τ = 2.055`, BASE `168.2 ms/cycle → 12.19 tok/s` (FACTS.md:13-17). Reference-engine decode tricks are all *latency-hiding* tricks: they touch `h` (share of `G` hidden under SSD reads) or the read path's effective `R`. None touches `B`, `τ` or `f`. They therefore cannot reach the `≤185 MB/token` requirement (FACTS.md:33).

| lever reachable from L37 | wall (ms/cycle) | tok/s | vs 12.19 |
|---|---|---|---|
| today (`h=0`, `R=4.84`) | 168.2 (measured) | 12.19 | — |
| `h=0.153` (hide the ≤5 ms/cycle host plumbing, README `20`) | 168.0 | 12.24 | +0.4% |
| `h=0.287` (all non-GPU-kernel fixed work, @15GB ledger FACTS.md:40-47: 10.78+3.48+2.28 of 57.57 ms) | 163.6 | 12.56 | +3.0% |
| `h=0.5` | 156.6 | 13.12 | +7.6% |
| **`h=1` — absolute overlap ceiling** | **140.2** | **14.65** | **+20.2%** |
| `R=6.69`, `h=0` (D19 ceiling, 72 T05) | 134.2 | 15.31 | +25.6% |
| **`h=1` + `R=6.69` — ceiling of this lens** | **101.5** | **20.26** | **+66%** |
| `h=1` + `R=6.69` − 12.4% unused prefetch (byte cut is not an L37 trick) | 88.9 | 23.12 | +90% |

These reproduce `model/frame.py`'s lever table (14.7 / 15.3 / 20.3 / 23.1, FACTS.md:137-143) to ±0.3 tok/s. `h=1` assumes there is enough SSD work to hide under — there is (140 ms/cycle of reads, FACTS.md:131-133) — so the binding constraint is *whether the fixed work is movable*, not SSD idle time.

**Physicist conclusion:** even granting perfect overlap and the measured SSD ceiling, L37 tops out at **20.3 tok/s**; the missing 4.1 tok/s must come from bytes/token (other lenses). The only L37-lever with real headroom, `h`, is capped at +20.2% and its *realisable* fraction is ≤3% (host plumbing is already ~5 ms/cycle; README `06`,`20`; GPU kernels are dependency-bound on the arriving expert bytes).

## 2. Empirical corroboration from the reference engine (not arithmetic)

`reference/lean-qwenflash/qwen38-flash-offload/docs/how-it-works.md:204-245` (same Qwen3.8-Flash-Next / 512-expert / top-8 family, RTX 3090 + RAID0 NVMe, its own timers over 9,288 tokens):

- With all its overlap machinery built, **every resource is still idle 35–75% of the time** (`:219`); PCIe 25%, NVMe 34%, DRAM 35%, CPU lane 65% (`:221-226`).
- Its own timeline model: today ~16 → "scheduling only: no NVMe stalls, no host waits" ~20 tok/s → hardware floors ~43 tok/s *at the same bytes/token* (`:231-237`).
- That is +25% from perfect scheduling, the same order as our `h=1` bound +20.2%. The reference engine independently confirms that overlap is a ~20–25% lever, not a 100% lever.
- It explicitly states that going past ~50 tok/s needs **fewer slow-tier bytes per token** (`:245`) — i.e. the reference engine's own authors reach the same byte-bound conclusion as FACTS.md:33.

## 3. Technique ledger — why each reference trick is not an idea here

| Reference technique (source) | Exact? | Status in Splash / dead-list | Bound and reason it cannot be an idea |
|---|---|---|---|
| Layer-ahead router prefetch — `how-it-works.md:156-169` (misses 40.2→21.9/tok, +13%) | yes (hint only) | Already shipped as `SPLASH_LOOKAHEAD_PARTIAL`, depth 1–6 (`wt-59-t4i/runtime/model/ExpertLookahead.hpp:3-32`); killed: D30, 05/09/11/14/36/38/39/46, 72 T07 | Moves bytes off the critical path but does not cut `B`; D30 live hit +5 pt, tok/s 9.095 vs 9.055 (72 tasks.md T07). Their +13% came from a 4-tier PCIe/RAID0 pipeline whose host stage was the bottleneck; ours is not (FACTS.md:26). |
| No per-layer host sync; device waits on **landed flags** — `how-it-works.md:133-150` (host+reply 1.9 ms/tok = 3% of wall) | yes | `wt-59-t4i/runtime/metal/CommandGraph.hpp:86-139` + `MetalBackend.mm:1685-1697` already use MTLSharedEvent signal/wait on the GPU; README `20` "no hidden bucket, launch plumbing ≈5 ms (5%)", `06` wrapper 0.4 ms/tok | Bound `h=1 → 14.65`, but the hideable piece here is ≤5 ms/cycle → **12.24 tok/s (+0.4%)**, inside ABAB spread. |
| CLOCK cache, warm start from `data/stats_own_dec.json` — `how-it-works.md:43-54` | yes | Replacement family killed: FACTS.md:115, README `17`, 67 spec ("Hawkeye +0.5 pt"); "persist hot set" D27 dead | Affects hit %, not a reference-only trick; ≤19.0 tok/s even at Belady (FACTS.md:143). |
| VRAM victim ring drained by DMA — `how-it-works.md:175-185` | yes | **N/A**: Splash arena holds read-only expert slabs; eviction drops the slot, there is no write-back to hide. Their cache is exclusive with a RAM tier, so eviction *must* copy back. | 0 bytes/token change; 0 ms saved. |
| Shared expert on a side stream — `qwen38/k_overlap.py:1-18` | **no**: ~2e-3 rel; different GatedMLP graph and add order | Splash fuses shared expert into the *same* MoE kernel with a fixed partial-sum order (`wt-59-t4i/runtime/metal/kernels/shared/moe.metal:7-12,115`); separating it changes that order | Cannot be made bitwise-exact without re-running the reduction in the original order, which costs more than it hides. |
| CPU tier compute RAM experts — `how-it-works.md:99-128` | **no**: KL 0.0047, top-1 agreement 0.986 | Violates exactness; neighbouring "CPU experts on arrival" 15 / D12 unbuilt and bounded | Killed. |
| `OMLX_MOE_OFFLOAD_IO_BATCH` async pread pool — `reference/omlx/omlx/patches/moe_expert_offload.py:245-249,394-449` | yes | Reader count killed; D19 measured SSD ceiling 6.69 < 6.875 gate (72 T05, FACTS.md:86) | `R=6.69, h=0 → 15.31`; full `R=6.69,h=1 → 20.26`, still short of 24.4; reader count already dead. |
| omlx "evaluating every resident tensor on every miss measured 22% slower" — `:470` | — | Negative result; Splash avoids it | Recorded as a mined negative, not a proposal. |
| Prefix cache / recurrent-state checkpoints — lean-qwenflash README | yes | TTFT lever, not decode tok/s; P12 killed on 1/4 greedy mismatch (72 T02) | 0 on the 24.4 decode metric. |

## 4. Idea records

**Zero.** Per `LENSES.md §Output`, this is a valid answer with reasons:

1. Every L37 lever is `h` or `R`; their joint ceiling is 20.3 tok/s (DERIVED above), so this lens alone cannot reach 24.4.
2. The realisable part of the largest lever is ≤3% (12.19 → 12.56), smaller than the ±0.2–1.0 tok/s cross-run spread (FACTS.md:12); a kill agent would correctly reject it as unmeasurable.
3. The remaining techniques are non-exact (side-stream shared expert, CPU tier), already shipped (lookahead, shared events, fused shared expert), inapplicable (victim ring), or already killed (CLOCK, reader depth, prefix cache).

**Single condition that would flip this verdict (not an idea, a watch-item):** if the existing `SPLASH_EXPERT_SLOT_TRACE` slot read_start/finish events (FACTS.md:148-149) were to show that **>25% of `G` = 32.73 ms/cycle is genuinely idle host wait that can be moved under an already-in-flight read**, then `h≈0.25–0.3` gives 12.56–12.9 tok/s, which is measurable and worth a kill test. Cheapest offline test: parse a saved slot trace, compute the fraction of the 32.73 ms fixed block with no GPU command buffer in flight, and compare to 5 ms (the already-known host plumbing). If the fraction is ≤5/32.73 = 0.153, do not open a spec. This needs no model load and no build.

No files were edited; no model, build, or git command was run.
