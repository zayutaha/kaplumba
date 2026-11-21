# L25 / contrarian — verdict: ZERO ideas

Lens L25 asks whether faster GPU kernels can help decode reach 24.4 tok/s. Under the
adopted frame they cannot, and the marginal versions are all already killed. The angle
worth keeping is a reframe, not an L25 idea (see final section).

## 1. The arithmetic kill (why GPU time is never the binding term)

DERIVED from FACTS (all numbers below are the coordinator's MEASURED/DERIVED values):

- Today 12.19 tok/s, τ = 2.055 tok/cycle, 168.2 ms/cycle (`FACTS.md:12-15`).
- 24.4 tok/s at the same τ needs cycle = 2.055 / 24.4 = **84.2 ms**, i.e. save **≈84 ms/cycle**
  (`FACTS.md:32`: 41.0 ms/token).
- Frame: `wall_cycle = G + B(1−f)/R`, with **G = 32.73 ms/cycle = ALL fixed GPU+host work**,
  R = 4.84 GB/s, f = 0.30, B ≈ 0.971 GB/cycle (`FACTS.md:128-132`).
- The SSD-read term B(1−f)/R ≈ 135–140 ms/cycle is ~4× larger than G. Even **G = 0**
  (delete every GPU kernel AND all host work) gives `FACTS.md:138`: **14.7 tok/s**.
- So the entire fixed component that L25 could touch is ≤32.73 ms/cycle, and the gap to
  close is 84 ms/cycle. You would have to remove 2.6× the whole fixed term. Impossible
  in principle; and you cannot delete the compute that produces the output anyway.
- The only per-bucket GPU ledger is @15GB (GPU kernels 41.03 ms of 123.41 ms/cycle;
  `FACTS.md:40-48`) and **no 10.7 GB bucket ledger exists** (`FACTS.md:48`). Different
  config/τ, so it is not directly subtractable — but it agrees directionally: GPU is a
  minority of cycle time, SSD bytes dominate. Confirming number: 2x needs ≤185 MB/token,
  a ÷2.56 **bytes** cut (`FACTS.md:33`), and Belady alone (perfect replacement) only
  reaches ~19.7 tok/s (`FACTS.md:36-38`). 24.4 is a bytes/overlap problem, not a GPU problem.

**Which FACTS number makes it impossible:** `FACTS.md:131,138` — G = 32.73 ms and
h=1 → 14.7 tok/s. GPU work is inside G; zeroing G still misses 24.4 by ~40%.

## 2. The empirical kill (dead list — nothing left to propose)

Every marginal L25 lever is already on the dead list with a measured kill:

- GPU-step-diet overall (shrink 77 ms non-SSD): **KILL**, best +0.4% vs +5% gate, inside spread
  (`work/w0/w0-F8e-c.md:152`; `README.md:5`).
- Dense dispatch fusion: **KILL (not built)**, ≤4.6 ms/cyc ≈4% upper bound (<5%); isolated q8
  kernel already 182–240 GB/s; pf2 variant 0% (`w0-F8e-c.md:153`; `README.md:22`,
  "19 dense-kernel-bandwidth").
- Remove host round-trips / sync: **KILL**, pickup+signal 3.5 + gap 2.3 = 5.8 ms (5.3%) is the
  *whole* prize and needs removing 48 host steps (`w0-F8e-c.md:154`).
- MoE tile variants staged_c128 / b2 / b2_c128: **KILL**, +0.4% / −1.7% / −2.5%, all inside
  spread; non-MMA tile +5–48% slower (`w0-F8e-c.md:155-156`; `FACTS.md:119-121`).
- "missing 33 ms" audit: **DONE**, full cycle reconciled (kernels 38.3, SSD wait 50.0, signal
  3.5, encode 1.3, other 7.5 ms) — **no hidden GPU bucket** (`README.md:24`; `FACTS.md:40-48`).
- GPU-side expert-wait overlap beyond shipped: **KILL**, headroom 2.7–4.2% <5% gate; shipped
  overlap 11.330 vs full 11.331 tok/s (~0%) (`work/w0/w0-F8e-c.md` overlap rows;
  `FACTS.md:113-122`).

Anything I would name as a new L25 idea is a re-description of one of these with a changed
label, so per rule 7 I propose none.

## 3. The angle everyone missed (cross-lens, not an L25 record)

The one kernel result that *did* pass was P29 fixed split-K: 1.7–3.7× kernel speedup,
bitwise-exact, sabotage-backed, KEPT (`72-sixteen-live-tests/tasks.md:14-22`). It is a
**prefill/paste (TTFT)** win — exactly where GPU compute is the bottleneck and bytes are
few. It says nothing about decode. The lesson is inverted: kernel work pays in prefill,
not in decode.

The untested decode direction is the opposite of "make kernels faster": the frame says
overlap o ≈ 0 (`FACTS.md:133`), i.e. the GPU sits idle while ~135 ms/cycle of SSD reads
drain. That idle silicon is a resource. Spending it on **exact recomputation that reduces
SSD bytes** (compute-for-bytes) attacks the term that actually binds, rather than the
32.73 ms that does not. This belongs to L45 / L20, and the narrow expert-wait overlap is
already shipped at ~0 gain, so it is a long shot — but it is the only way GPU hardware
enters the 24.4 picture, and no L25 "faster kernel" idea can.

- confidence: high (on the zero-idea verdict); the reframe is low confidence for decode
  until an L45/L20 offline proof exists.
