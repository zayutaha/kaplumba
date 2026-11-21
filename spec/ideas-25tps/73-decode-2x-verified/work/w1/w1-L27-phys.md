# L27 — Host overhead per cycle — stance: physicist

**Verdict: ZERO idea records.** L27 is bounded to ≤+15.5% absolute and ≤+4% realisable,
against the +100% required. Every sub-lever is already on the dead list, and the one
that was open has since been measured to death. No changed condition at 10.7 GB raises
its value — the kill gets *stronger* there.

## 1. Bound derivation (all numbers cited)

Frame (FACTS.md:131): `wall_cycle = G + B·(1−f)/R`, `G = 32.73 ms/cycle` = fixed GPU+host,
overlap `o ≈ 0`. BASE `wall = 168.2 ms/cycle`, 12.19 tok/s, τ = 2.055 (FACTS.md:12-15).
Target 24.4 tok/s = 41.0 ms/token (FACTS.md:32) → **84.25 ms/cycle**, i.e. a cut of
**83.95 ms/cycle** (DERIVED).

- **Ceiling of the WHOLE fixed family (GPU + host):** delete all of `G` = 32.73 ms →
  135.5 ms/cycle → 15.2 tok/s (DERIVED). Independent check: `frame.py` "hide all fixed
  time (h=1): 14.7" (FACTS.md:138). So even erasing 100% of GPU+host fixed time leaves
  ~9 tok/s short. L27 owns only a *subset* of G.
- **L27's share of G.** Only closed ledger is @15 GB (FACTS.md:40-48): host staging
  10.78 + pickup 1.82 + signal 1.66 (`3.48` combined, :46) + gap 2.28 = **16.54 ms/cycle**
  of fixed = 28.7% of that ledger's fixed 57.57 ms (DERIVED). No 10.7 GB bucket ledger
  exists (FACTS.md:48 — NOT FOUND). Scaling 28.7% onto `G=32.73` gives **≤9.4 ms/cycle**
  host at 10.7 GB (GUESS; ratio transfer, not measured).
- **Hard physical bound for L27 at 10.7 GB:** remove all 9.4 ms → 158.8 ms/cycle →
  **12.94 tok/s (+6.2%)** (DERIVED). Generous bound using the full 16.54 ms absolute →
  151.7 ms/cycle → **13.55 tok/s (+11.1%)** (DERIVED). Cross-check from the other
  codebase: "Zero-host ceiling +15.5%" (`70-sixteen-at-10gb/ideas/EXTREME_LOG.md:73`) →
  14.08 tok/s at BASE (DERIVED). Three routes agree: **L27 ≤ +15.5%, usually ≤ +6%.**

## 2. The realisable part (much smaller than the bound)

The headline "host staging 10.78 ms" is **not serial time** that can be removed. The
gpu-step-diet trace split it: the ~26.8 ms `issue→finish` (early-ahead planning + again-prep)
*already runs under in-flight reads*, and true pre-read staging is only **0.18 ms/cycle**
(`spec/splash-gpu-step-diet/implementation_notes.md:19-20`;
`spec/splash-gpu-step-diet/evidence/ld-split.txt:2`, via `w0-F8e-c.md:156`). That measurement
killed the previously-open "D1 host planning before first read" (>=6.2 ms needed, 0.18 found;
`spec/splash-overlap-expert-wait/implementation_notes.md:7-9,57`).

Genuinely serial host work left:
| item | ms/cycle | src |
|---|---|---|
| pickup + signal | 3.48 | FACTS.md:46 |
| finalize→submit gap | 2.28 | FACTS.md:47 |
| pre-read staging | 0.18 | gpu-step-diet:20 |
| **total removable** | **≈5.94** | DERIVED |

At 10.7 GB that is 5.94/168.2 = **3.5%** → 162.3 ms/cycle → **12.66 tok/s (+3.9%)**
(DERIVED). At 15 GB the same 5.8 ms was correctly called "the whole prize, 5.3%"
(gpu-step-diet:37). Implementation ceilings are all below their own 5% gates:
48→1 host steps ≤+0.45 tok/s / ≤4.7% (`w0-F8c-c.md:63`, `EXTREME_LOG.md:72`); persistent
kernel / one command buffer +3–5% (`EXTREME_LOG.md:44`); monolithic graph showed no clear
timing gain and the estimate was withdrawn (`w0-F8b-b.md:38`). ExpertStore bookkeeping is
negligible: SsdReaders pickup 116 ms / 3,024 loads vs 8.82 s host work (`w0-F8e-c.md:78`);
repack dispatch 13.755 ms → ≤2.28% (`w0-F8e-c.md:138`).

## 3. Why zero ideas (dead-list check)

- Closest dead item: **Idea 3 "overlap host read-plan build"** (`60-decode-speed-freebuff/ideas.md:98-112`,
  ceiling 10.78 ms, GUESS 3–5 ms). Changed condition since? None favourable: it was then
  measured at 0.18 ms (gpu-step-diet:20). The ceiling itself was inflated — the 10.78 ms
  is mostly already-overlapped planning.
- **Idea 4 finalize→submit gap** (2.28 ms, `60…/ideas.md:114-123`): tested as a monolithic
  graph, no clear gain, estimate withdrawn (`w0-F8b-b.md:38`).
- **Idea 5 pickup+signal / 48 host steps** (`60…/ideas.md:125-131`): 48→1 ≤4.7%, persistent
  kernel +3–5% — ceiling kills (`EXTREME_LOG.md:44,72`).
- **Host planning / D1** (`w0-F8a-a.md:75`, `w0-F8b-b.md:35`, `w0-F8e-b.md:35`): 0.18 ms vs
  6.2 ms gate. **Dense dispatch fusion / host round trips** (`w0-F8e-c.md:153-154`): ≤4.6% /
  5.8 ms is the entire prize. **SsdReaders bookkeeping**, **repack dispatch**: KILL above.
- **Decisive number against a re-proposal at 10.7 GB:** the cycle there is *longer*
  (168.2 ms vs 123.4 ms @15 GB, FACTS.md:15 vs :41). A fixed ~5.9 ms host cost is a
  *smaller* fraction (3.5% vs 4.8%). Nothing about the 10.7 GB config makes L27 more
  valuable; memory delta would be 0 MB either way, so it cannot even buy arena slots.
- It also cannot combine into a 2x stack: the whole fixed family (GPU+host, L25+L27+L22)
  is only 32.73 ms of the 168.2 ms cycle, and deleting it all yields 15.2 tok/s
  (`frame.py` h=1). L27 is at most a ~+3–4% stack term.

## 4. Cheapest offline test (if the coordinator wants the bound tightened)

None exists in pure offline data — host ms cannot be derived from `routes.jsonl`
(`FACTS.md:100-109`). The only way to close the NOT FOUND at FACTS.md:48 is one live,
env-gated timing run at `--expert-memory 4950M` using the shipped
`SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100`, FACTS.md:149)
plus the existing LD/RD/BLK/TAIL stamps (`gpu-step-diet:4-7`). That is implementation-phase
work and out of scope for this read-mode helper. Until then treat L27 as **≤+4%,
confidence high on the bound / med on the exact 10.7 GB split**, and exclude it from the
2x plan except as a small stack appendix.
