# W1 lenses — one lens + one stance per helper. FACTS.md is committed (2ef948fa).

Read `FACTS.md` first (especially §What 2x requires: ≤185 MB/token, and Belady alone ≈19.7 tok/s): its numbers are the only ones you may build gain arithmetic on, besides numbers you cite
yourself. Read `FACTS.md` §Dead before proposing anything.

## Stances (your prompt names one)
- **archaeologist**: find mechanisms that are half-built, flag-gated off, or tuned for the 15 GB config inside the
  engine source (`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`), and say what they would do at 10.7 GB.
- **physicist**: derive bounds. What is the most this lens can give, from FACTS numbers? Then find the realisable
  part.
- **literature**: exact methods from papers and engines (2023-2026) for SSD/flash-offloaded MoE and speculative
  decoding. Name the paper or engine, the method, and why it is or is not exact and new here. Use only what you
  know or what exists on disk (`reference/`); no web access.
- **contrarian**: attack the frame. What must be true for this lens to contribute to 24.4? Which FACTS number makes
  it impossible? Is there an angle everyone missed?
- **integrator**: combinations. Which pair of mechanisms from this lens and another lens multiply rather than
  add? What does today's shipped stack do that blocks this lens?

## Output: ≤3 idea records (fewer, better ideas beat many weak ones). Zero ideas is a valid answer, if you say why.
```
### IDEA <short title>
- lens / stance:
- mechanism: (3-6 lines, concrete: which code, which data structure, what changes)
- exact because: (why greedy tokens and the sampling distribution cannot change)
- memory delta: (+/- MB, which component; must keep total ≤10.7 GB)
- gain arithmetic: (from FACTS numbers: change in bytes/token, τ, or ms/cycle → tok/s via FACTS §Speed relation;
  show the steps; label DERIVED/GUESS)
- dead-list check: (the closest dead idea, cited, and the specific changed condition)
- cheapest offline test: (data + script that would prove or kill it without the model)
- confidence: low / med / high, with one-line reason
```

## Lenses
### A — more cache hits from the same RAM
- L01 Replacement policy at 2362 slots: can a realisable policy close the LRFU→Belady gap at THIS size? The gap may
  differ from the 15 GB one. Data: routes.jsonl.
- L02 Memory reshuffle: from the FACTS memory ledger, which MOVABLE MB can go to the arena without changing outputs?
  Gain via the cache-size curve.
- L03 Lossless compaction of experts IN RAM: bit-level recoding of IQ3_S fields, decoded inside the matvec, so more
  slots fit per GB.
- L04 Lossless recoding ON SSD: fewer bytes per miss (entropy of IQ3_S grid indices, signs and scales). Does
  generic zstd's failure rule out field-wise coding?
- L05 Sub-expert granularity: cache gate/up/down separately, partial residency, per-matrix eviction.
- L06 Arena packing efficiency: expert formats differ in size (460,800 … 921,600 B pieces). How much of the arena
  is padding or slot-size waste? Could variable-size slots fit more experts?
- L07 Cross-turn: refill between turns, carry-over, prefetching during user think time.
- L08 Prefill/decode interplay inside a turn: what the prompt prefill evicts, and the cost at reply start.
- L09 Duplicate bytes across experts (shared scales, codebooks, identical blocks) stored once.
### B — more committed tokens per byte read
- L10 Multi-candidate verify (RRSw / SpecInfer) with the existing ranked candidates: τ vs rows, plus the
  expert-union cost of sibling rows from routes.
- L11 Expert-aware tree shaping: choose tree nodes by their marginal miss cost (exact acceptance holds for any tree).
- L12 Cache-aware proposal distribution: reweight q toward tokens whose experts are resident. Standard speculative
  sampling stays exact for any q. Weigh the τ loss against the byte saving.
- L13 Bytes spent on rows that end up rejected: ordering, lazy rows, two-phase verify.
- L14 Width chosen from cache state (more rows when warm, fewer when cold).
- L15 Near-deterministic tokens (punctuation, closing tags, code) verified cheaply.
- L16 Drafter-side signals that predict cache-friendly cycles.
### C — overlap (SSD busy all the time)
- L17 SSD idle-gap anatomy at 10.7 GB: what causes the idle time, and exact work that could fill it.
- L18 Per-arrival expert compute: compute each expert when its read lands, with a fixed combine order.
- L19 Queue discipline: demand priority, longest-first, reader counts, split reads for parallelism.
- L20 Cross-layer pipelining: start layer l+1 reads or dense work before layer l's experts finish.
- L21 Router prediction with exact fallback (prefetch only): accuracy at 10.7 GB vs wasted bytes, and why prefetch
  was flat before (72 D30).
- L22 GPU-side event waits, command buffer structure, and host sync points per layer.
- L23 Direct-to-Metal reads: drop the staging copy, and free the staging memory.
- L24 Drafter placement: run the drafter inside SSD-bound phases.
### D — fixed compute time
- L25 GPU kernel ms per cycle at 10.7 GB: the biggest kernels and their bandwidth efficiency; exact speedups.
- L26 Drafter cost per cycle; exact reductions.
- L27 Host overhead per cycle (planning, staging, ExpertStore bookkeeping).
- L28 CPU P-cores (SME/AMX/NEON) as a second compute engine for arriving experts, exact fixed-order.
- L29 ANE for anything bit-exact (check whether it can be at all).
### E — disk layout and read path
- L30 Co-activation layout: group co-used experts so one read fetches several. Offline sim on routes.
- L31 Read size and alignment: SSD efficiency per read size; merging adjacent reads.
- L32 SSD parallelism model: why decode averages ~4.4 GB/s when the ceiling is ~6.7.
### F — frame, bounds, literature, archaeology
- L33 Contrarian frame: enumerate every equation-level path to 24.4 and test each against FACTS.
- L34 Information bound: minimum bytes/token at 2362 slots given routing statistics (Belady × τ). Is 2x possible
  within the rules at all?
- L35 Literature: exact MoE offloading (MoE-Infinity, ProMoE, Fiddler, ExpertFlow, fMoE, DAOP, Klotski,
  MoE-Lightning, EdgeMoE, PowerInfer-2, LLM-in-a-flash, …). Which exact ideas have not been tried here?
- L36 Literature: speculative decoding for offloaded MoE (expert-aware drafting, tree drafts, cache-aware
  verification), exact only.
- L37 Reference engines on disk (`reference/omlx`, other `~/.kaplumba/dev/*` trees): decode tricks for streamed MoE.
- L38 Engine archaeology 1: SPLASH_* flags implemented but off by default, or never tested at 10.7 GB.
- L39 Engine archaeology 2: thresholds and limits tuned for 15 GB that are wrong at 10.7 GB (PREFETCH_LIMIT=10,
  AHEAD_READERS, read-ahead depth, slot margins).
- L40 Interactions: shipped flags that hurt at the smaller arena (read-ahead displacing demand, lookahead reuse).
- L41 The sampling preset (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5): how it shapes acceptance
  and τ; exact tricks.
- L42 Multi-turn and time locality: expert reuse across cycles and replies.
- L43 Memory reshuffle 2: KV/GDN state sizing vs context length, lane state, PLE, lm_head residency.
- L44 Per-layer decomposition: which layers dominate misses; per-layer strategies.
- L45 Compute-for-bytes trades: anything exact that recomputes instead of reading.
