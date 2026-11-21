# L01 / literature — replacement policy at 2,362 slots

## Framing (read first)

Replacement is **exact by construction**: it changes which expert bytes are read, never the values
combined, so greedy tokens and the sampling distribution cannot move. Every idea below clears the
exactness bar trivially; the only question is gain, and that is where this lens fails.

Hard bounds from FACTS (all DERIVED arithmetic shown):

- BASE = 12.19 tok/s, 472.6 MB/token, τ 2.055, hit 52.0%, reads/token 196.5 (`FACTS.md:12-15`).
  Effective flags-ON cost 14.76 + 0.142·MB/token (`FACTS.md:24`).
- Target 24.4 tok/s = 41.0 ms/token → ≤185 MB/token (`FACTS.md:32-33`).
- Belady (perfect *offline* replacement) at 2,362 slots = 74.2% hit vs LRU 53.0%, gap 21.1 pt
  (`FACTS.md:36,90-91`; `69-ten-gb-no-loss/implementation_notes.md:129-133`). Belady@2362 =
  LRU@4464, i.e. perfect replacement merely reproduces the 15 GB hit rate (`FACTS.md:36-38`).
- Belady → reads/token 409×0.258 = 105.5 → ≈254 MB/token → 14.76 + 0.142×254 = 50.8 ms →
  **≈19.7 tok/s** (`FACTS.md:36-38`); Frame model says 19.0 (`FACTS.md:143`). **Below 24.4.**
- To reach 185 MB/token by replacement alone needs hit ≈81.2% (185/2.405 = 77 reads/token;
  1 − 77/409 = 0.812, DERIVED). From the measured Belady curve, 81% needs ≈3,100 slots
  (3,000→79.8%, 4,000→85.6%; `69-ten-gb-no-loss/implementation_notes.md:133`), i.e. **+~740 slots
  ≈ +1.45 GB** arena (2.006 MiB/slot, `FACTS.md:52`). The memory ledger has **nothing movable**
  (`FACTS.md:61-62`), so this is forbidden.
- Decisive mechanism finding: horizon-limited Belady with LRU fallback is *exactly LRU* for
  H ≤24 blocks and 56.8% at H = 48 (one whole cycle); the 21-pt gap needs multi-cycle future
  knowledge (`FACTS.md:96-98`; `69-ten-gb-no-loss/implementation_notes.md:155-169`). Therefore
  "all causal policies captured 0–0.5 pt of the 21-pt Belady gap"
  (`70-sixteen-at-10gb/ideas/EXTREME_LOG.md:87-90`; `work/w0/w0-F8c-b.md:54`) and the project's
  own conclusion is "the 21-point headroom requires true future knowledge and cannot be captured
  by any causal policy available here" (`69-ten-gb-no-loss/implementation_notes.md:169`).

## Literature triage (2023-2026; only what I know / is on disk, no web)

| Paper / engine | Replacement-relevant method | Exact? | New here? |
|---|---|---|---|
| MoE-Infinity (ASPLOS'24, PVCache), Fiddler (ATC'23), ExpertFlow, ProMoE, MoE-Lightning (PPoPP'24, iFIFO), DAOP, Klotski, EdgeMoE, PowerInfer-2 (OSDI'24), LLM-in-a-flash | frequency/activation-score admission, LRU/iFIFO, activation prefetch | yes (eviction) | **No** — arena + read-ahead + 1-layer lookahead already ship (`FACTS.md:10,80,84`); prediction/prefetch and iFIFO dead (`FACTS.md:114-115`; `w1-L21-lite.md:11-19`, `w1-L32-lite.md:13-15`). Other W1 literature helpers own these; I do not re-propose them. |
| FlashMoE (2601.17063), learned ML cache policy | learned recency/frequency blend | yes | **No** — +51% hit claim already killed against measured kept-hit ≤+0.5 pt (`w0-F8a-a.md:87`; `26-haiku-idea-sweep/out/h4-literature.md:18,91-92`). |
| ARC, LRFU32, LFU / W-TinyLFU, Hawkeye+protect, GDSF / byte-weighted, hot-pin, layer-aware, co-activation, hazard, reuse-distance, decayed frequency, cycle-phase victim predictor | classic + learned replacement | yes | **No** — all measured and killed at this geometry; ARC 10.45 / LRU 11.21 / LRFU32 12.31 vs shipped default 12.1–12.5 (`69-.../implementation_notes.md:347-348`; `FACTS.md:115`); Hawkeye +0.43/+0.51 pt (`w0-F8a-a.md:98`); W-TinyLFU below LRU (`w0-F8a-b.md:62`); byte-weighted ≤+1 pt (`w0-F8d-a.md:13`); LRFU 44.5→19.5% / decayed freq 42.7→29.9% in sim (`69-.../implementation_notes.md:151-161`). |
| **S3-FIFO** ("FIFO queues are all you need", 2023), **SIEVE** (2024), **LeCaR/CACHEUS** (2018/2021), **GLIDER** (2019) | tiny probabilistic-promotion / hand-sweep / policy-harvesting / reuse-distance causal policies | yes | **Yes — not mentioned anywhere in this repo** (grep over `spec/ideas-25tps` for these names: 0 hits). These are the only untried replacement-policy family. |

## Idea

### IDEA 1 — Replay S3-FIFO / SIEVE / LeCaR-CACHEUS / GLIDER at 2,362 slots, offline only
- lens / stance: L01 / literature — the only replacement-policy family not yet triaged here.
- mechanism: Add these five causal policies to the existing 2,362-slot simulator keyed on `(block, expert)`
  from `routes.jsonl` (same cache key as `69/bench/sim_policy.py`). S3-FIFO = probationary + small
  protected FIFO with probabilistic promotion on hit; SIEVE = one FIFO queue + a sweeping "hand"
  that clears a visited bit; LeCaR/CACHEUS = online choice among LRU/LFU by shadow-hit feedback;
  GLIDER = bounded reuse-distance estimate demotion. No engine change, no new buffer: these are
  drop-in victim-selection rules over the same slot table. This is a **search-closing test**, not a
  proposed 2x lever.
- exact because: victim choice only decides what is re-read from SSD; the combining math and all
  expert values are unchanged, so tokens and sampling distribution are bit-identical. (This holds
  for every replacement policy, which is why exactness never binds here.)
- memory delta: 0 MB steady (a few shadow-history counters, <1 KB per policy; no arena or staging
  change). Total stays ≤10.7 GB (`FACTS.md:50-62`).
- gain arithmetic: Expected ≤0.5 pt hit over the shipped policy, because all causal policies were
  measured at 0–0.5 pt of the 21-pt gap (`EXTREME_LOG.md:87-90`) and frequency-family policies
  *hurt* at this geometry (LRFU 44.5→19.5%, `69-.../implementation_notes.md:155-161`). 0.5 pt hit
  ≈ +1% tok/s, inside the ±0.2–1.0 cross-run spread (`FACTS.md:12`). **Ceiling:** even a perfect
  Belady policy is only ≈19.0–19.7 tok/s (`FACTS.md:36-38,143`) vs the 24.4 target, because
  replacement cannot touch the 25.8% residual miss rate at 2,362 slots nor the G/R levers. A positive
  sim result could only ever be a minor stacking lever, combined with the overlap family
  (`h`, `R` in `FACTS.md:136-145`) — never a standalone path to 2x. (DERIVED throughout.)
- dead-list check: closest kills are "online replacement policy overall — at most +1% from
  replacement" (`w0-F8c-a.md:44`), Hawkeye +0.43/+0.51 pt (`w0-F8a-a.md:98`), and "all causal
  policies captured 0–0.5 pt of the 21-pt Belady gap" (`w0-F8c-b.md:54`). What changed since the
  kill: **nothing about the workload or memory** — only that these five specific algorithms were
  never named or run in any of the 42 W0 reports. That is a reason to spend a few CPU-seconds on a
  replay, not a reason to expect a different answer; the multi-cycle non-causality finding
  (`implementation_notes.md:169`) applies to them too.
- cheapest offline test: Python replay over `69-.../evidence/t3/oracle/routes.jsonl` (81.8 MB;
  `{"type":"routes","block":…,"verify_rows":[…],"selected":[…]}` — use `selected` as the
  `(block, expert)` access stream, `512` = shared sentinel). Capacity 2,362. Controls that must
  reproduce published numbers before any result is believed: LRU 53.0%, Belady 74.2%
  (`implementation_notes.md:129-133`). Then run the five policies; kill gate = any policy
  < LRU + 0.5 pt. No model load, no GPU, no build (WORKER-RULES §1). Caution the sim/live LRFU
  mismatch (`FACTS.md:94-95`): a sim win would still need live confirmation, but the ceiling above
  means it is not worth a model run.
- confidence: **low** that any of them beats LRU by a meaningful amount (the gap is proven
  non-causal); the deliverable value is closing the last untried literature family with a
  zero-GPU test.

## Verdict / hand-offs

- **Zero GPU runs and zero engine edits warranted from L01.** Even a clairvoyant replacement policy
  tops out at ~19.7 tok/s, below 24.4, and the shipped LRFU is already the best live policy measured
  (`69-.../implementation_notes.md:347-348`). The 2x has to come from bytes-per-miss, τ, or overlap
  levers, not from which 2,362 slots are kept.
- Cross-lens note (not claimed here): the one replacement-adjacent idea the dead list does *not*
  cover is weighting eviction by per-expert **page-cache residency** — a cost-aware/GDSF-style
  variant of the shipped `f = 0.301` page-cache L2 (`FACTS.md:10,88,131`). It needs `mincore`
  bookkeeping and sits on the "no overhead margin" line (`FACTS.md` project constraints), so I
  hand it to L21 (which already owns "page-cache-warming to raise f", `w1-L21-lite.md:64`) rather
  than propose it under L01.
