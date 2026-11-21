# w1-L35-phys — L35 (exact MoE-offloading literature), stance = physicist

Read-only: no model, no build, no edit outside this file. Paper names recalled from knowledge (stance forbids web);
**no paper speedup is used in gain arithmetic** — every number below is from `FACTS.md` with `path:line`, or is
labelled DERIVED from it. Frame numbers reproduced by running `model/frame.py` (offline math) this session.

## Bounds first (the physicist's answer to "what can this lens give?")

L35's named works work by only three physical levers: raise hit rate (serve more experts from RAM), move bytes in
time (prefetch/overlap), or change what a read costs. Bound each from FACTS, then the realisable part falls out.

**B1 — byte floor of the cache-hit family (Belady bound).** At 2362 slots the *offline optimum* hit is 74.2%
(`FACTS.md:36-38,91`); no online literature policy can beat its own offline optimum. Misses ≥ 409×0.258 = 105.5/token
(409 routed/token, `FACTS.md:14`; DERIVED), ×2.405 MB/read (`FACTS.md:70`) = **≥253.8 MB/token** (DERIVED).
At today's R, f, h the frame (`model/frame.py:15-19`; G=32.73 ms, R=4.84 GB/s, f=0.301, `FACTS.md:131-132`) gives
**19.02 tok/s** (frame run; `FACTS.md:143` quotes 19.0). Hard ceiling of MoE-Infinity / ProMoE / Fiddler-hot-set /
ExpertFlow / MoE-Lightning / EdgeMoE-hot-resident *insofar as they improve hit*: **19.0 tok/s, 5.4 short of target**.

**B2 — you cannot reach target by trimming prefetch alone.** Demand bytes = 267.26/650.76 × 472.6 = **194.1 MB/token**
(DERIVED from `FACTS.md:13-14`); removing only unused prefetch (12.4%, `FACTS.md:13`) gives 414.0 MB/token. Both
exceed the 185 MB/token (`FACTS.md:33`) and 174 MB/token frame (`FACTS.md:144`) requirement. So the literature must
*raise hit*, not merely avoid waste — but B1 caps that at 253.8 MB/token. The two bounds pinch: hit-only is too weak,
waste-trim-only is too weak.

**B3 — compute is not the binding term.** As x→0 the frame floor is τ·1000/G = 2.055·1000/32.73 = **62.8 tok/s**
(DERIVED). Bytes dominate today (fixed work G is only 32.73 of 168.2 ms/cycle, `FACTS.md:40-47,131`). Literature
offloading only changes *when bytes arrive*; it cannot change the set of expert bytes that must be applied. So no
offloading paper attacks the dominant term except through B1/B2.

**B4 — the h threshold (my sharp result).** The cache family crosses target ONLY when paired with overlap (h) or full
SSD rate (R). Solving the frame (DERIVED, `model/frame.py`) for h at the Belady byte floor x=253.8:

| at f=0.301 | h needed for 24.4 |
|---|---|
| R=4.84 (today) | **0.73** |
| R=5.5 | 0.45 |
| R=6.0 | 0.28 |
| R=6.69 (ceiling, `FACTS.md:86`) | 0.09 |
| R=6.69, f=0.45 | 0.00 (Belady alone suffices) |

Equivalently Belady + h=1 = 27.28 tok/s, + R=6.69 = 23.56, + both = 37.71 (frame run; `FACTS.md:142` quotes the
last). **This reconciles the two sibling L35 reports**: lite's "family-wide ≤23.1" holds at h=0/partial overlap;
cont's "overlap is the only lever" is the h column above. The truthful physicist statement: B1 alone fails, but
B1 × (h≥0.73 at today's R) crosses 24.4 — a *multiplier*, not a standalone solution.

## Verdict on the assignment question ("which exact ideas have not been tried here?")

None of the named works is both untried and independently sufficient. Mapping (full survey in `w1-L35-lite.md`):
predictive prefetch/cache (MoE-Infinity, ProMoE, ExpertFlow, DAOP, MoE-Lightning, EdgeMoE-hot, Fiddler) — shipped
depth-1 lookahead + read-ahead (`FACTS.md:10,80`), deeper prediction dead (`FACTS.md:114`; 72 D30 hit +5 pt, tok/s
flat, `72-sixteen-live-tests/tasks.md:30-33`); fine-grained/sub-expert (fMoE, PowerInfer-2, Klotski) — experts are
dense, gate/up/down share one slot, no intra-expert sparsity (`w1-L05-lite.md`, `SIXTY_SHORTLIST.md:120-125`);
bitwidth (EdgeMoE compressed) — quant change, forbidden (`spec.md:28-30`); multi-batch pipeline (Klotski) —
single-user non-goal (`AGENTS §8`). The **one** exact, untried mechanism is literature *pipelining/overlap* (ExpertFlow /
Klotski chunked pipeline / MoE-Lightning pipeline / Fiddler CPU-GPU orchestration) → frame lever h, whose gating
measurement (SSD busy % at 10.7 GB) is explicitly NOT MEASURED (`FACTS.md:148-149`). One idea record below.

### IDEA Overlap fixed GPU work with in-flight expert reads (literature pipelining → frame lever h)
- lens / stance: L35 literature / physicist. Chosen because B3 makes bytes the binding term and B4 makes h the only
  literature-touchable lever that can lift the cache family past its 19.0 ceiling; bounded accordingly.
- mechanism: In Runtime/ExpertStore, issue the next layer's expert read-ahead (1-layer lookahead already ships,
  `FACTS.md:80`) at GPU-kernel *submission* of the current layer, not after it completes, so the ~140 ms/cycle SSD
  window covers part of G=32.73 ms/cycle fixed GPU+host work (`FACTS.md:131`). Keep demand-first deadlines and
  PREFETCH_LIMIT 10 (`FACTS.md:10,84`) so no extra bytes issue; measure with the shipped `SPLASH_EXPERT_SLOT_TRACE`
  read_start/finish events (ExpertStore.cpp:100, `FACTS.md:149`). Changes *when* bytes are read, not which.
- exact because: only read-issuance/compute-invocation timing changes; routing, verify row set, per-expert weights and
  fixed combine order untouched (fixed slot order + ID-sorted staging, `w1-L35-lite.md` exactness note). No skip,
  no reweight, no format change → greedy tokens and sampling distribution identical by construction.
- memory delta: 0 MB (reuses fixed 0.220 GB staging lane + existing arena, reads capped at today's limit;
  `FACTS.md:50-62`). Total stays ≤10.7 GB.
- gain arithmetic: frame run (all DERIVED from `FACTS.md:131-132,144`): h:0→1 alone 12.19→14.65 tok/s; h=1+R=6.69
  →20.25; h=1+R=6.69−12.4% bytes →23.12 — **all < 24.4**. Only when stacked with the B1 byte cut does h pay:
  at x=253.8, h≥0.73 (R=4.84) or h≥0.09 (R=6.69) reaches 24.4 (B4 table). Honest standalone bound: **+2.5 tok/s**;
  this is necessary-but-not-sufficient, a multiplier on L01/L02/L17/L20/L32 byte cuts, not a solution.
- dead-list check: closest kills — deeper lookahead / wavefront verify / unconditional tree verify (`FACTS.md:116`),
  72 D30 (`FACTS.md:121`, tasks.md:30-33), P21 "read expert once" (`SIXTY_SHORTLIST.md:125`). Changed condition:
  those killed *verify-row* lookahead and PLE gather, not GPU-kernel/SSD overlap; and the idea's specific gate —
  SSD busy % — is unmeasured (`FACTS.md:148-149`). If the census shows SSD ≥95% busy during GPU kernels, h is
  unattainable and this dies too.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, `FACTS.md:101-103`) plus any
  saved `SPLASH_EXPERT_SLOT_TRACE` timeline; compute per-cycle SSD busy % and the gap between read completion and
  first dependent GPU kernel. No model load. Gate: busy ≥95% → KILL; ≥10 ms/cycle of SSD-idle-while-GPU-busy → h real.
- confidence: med — exactness and memory trivial; but h is uncalibrated (`FACTS.md:136`), 1-layer lookahead may
  already overlap, and the gating measurement is missing. The bound (B4) is high-confidence regardless.

**No further literature ideas** — every other named work reduces to a dead policy, a forbidden format change, or a
false enabling premise (disposition above + `w1-L35-lite.md`). Proposing them violates WORKER-RULES §7. The physicist
bottom line: this lens cannot deliver 24.4 alone; it contributes at most the h-multiplier, and only becomes sufficient
after another lens drives bytes toward the 253.8 MB/token Belady floor AND SSD rate toward 6.69 GB/s.
