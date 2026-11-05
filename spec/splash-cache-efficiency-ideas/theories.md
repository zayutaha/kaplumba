# Five verified theories about the expert cache

Every number below is reproduced from committed evidence by the `awk` commands
recorded in `implementation_notes.md`. "Verified" here means: the arithmetic is
exact, the inputs are committed counters, and the recomputation is stated so
another agent can re-run it. It does **not** mean the live causal claim is
proven — where a theory depends on a live measurement that has not been made,
that is called out and assigned to R0.

Evidence used:

- `../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/miss-join-results.json`
- `../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/miss-state-results.json`
- `../splash-iq3-read-ahead-42-47tps/evidence/t0-existing-screen/` (receipt)
- `../splash-iq3-cache-split-42tps/spec.md` (measured outcome)

Corpus behind the join: 109,680 decode route groups, 327,984 active rows,
2,804,489,651,200 B of demand miss bytes.

---

## H1 — Speculative read-ahead cannot reduce bytes. It strictly adds `candidate − matched`.

**Statement.** For any predictor with precision `p < 1`, issuing a speculative
read for a set of expert bytes adds `candidate_bytes − matched_bytes` to total
source traffic. A matched candidate replaces a demand read (net zero); an
unmatched one is pure addition. Therefore read-ahead is a **latency** instrument,
never a bandwidth instrument.

**Verified.** `miss-join-results.json`, all five candidate-set sizes:

| k | candidate GB | matched GB | added GB | added / demand | precision | marginal efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 595.7 | 190.7 | 405.0 | +14.4% | 0.320 | — |
| 2 | 1,154.8 | 359.4 | 795.4 | +28.4% | 0.311 | 0.432 |
| 4 | 2,222.9 | 645.1 | 1,577.8 | +56.3% | 0.290 | 0.365 |
| 10 | 5,172.9 | 1,200.9 | 3,972.0 | +141.6% | 0.232 | 0.232 |
| 20 | 9,605.9 | 1,631.1 | 7,974.8 | +284.4% | 0.170 | 0.107 |

Marginal efficiency is `Δmatched / Δadded`: the fraction of each additional
speculative byte that replaces a demand byte. It is below 0.5 at every step and
falls monotonically.

**What it proves.** No admission or prediction policy can lower bytes per token.
The read-ahead spec's phrase "reduce expert source reads" is unattainable by
prediction; only capacity, dedup, compression and fewer reads per emitted token
can lower it.

**What it does not prove.** That read-ahead is useless. A byte read early can
still remove exposed wait, which is exactly what R0 measures. The theory says the
choice must be justified in **milliseconds saved**, not bytes reduced.

**Consequence.** Every idea that increases candidate count is byte-negative by
construction (H1) and must pay for itself in latency. The programme must adopt a
"ms saved per added GB" criterion, and the default candidate count under byte
pressure is zero.

---

## H2 — 42 tok/s requires the clairvoyant cache *and* the unverified 4.8 GB/s at the same time.

**Statement.** At the live 4,385-slot capacity the best possible hit rate is
~85.4% (offline bound). Scaling the measured 70.0% demand of 30.2 GB per 128
outputs to that hit rate gives **14.70 GB**. The 42 tok/s budget at the spec's
own 4.8 GB/s planning rate is **14.63 GB**. The ratio is 1.00x: the target sits
exactly on the clairvoyant line.

**Verified.**

```
miss scaling  (1 - 0.854) / (1 - 0.700) = 0.146 / 0.300 = 0.4867
oracle demand 30.2 GB x 0.4867 = 14.70 GB
budget at 42 t/s   3.048 s x 4.8 GB/s = 14.63 GB
ratio 14.70 / 14.63 = 1.005
```

**What it proves.** The 42 target as specified is not a margin: it consumes
100% of the clairvoyant cache's benefit and 100% of an assumed device rate that
was never measured on this host. Any imperfection in either term puts it over.

**What it does not prove.** That 42 is impossible in principle — a bigger arena
raises the hit ceiling and a faster effective read path raises the budget.

**Consequence.** No causal predictor can reach 42 at 4,385 slots. The parent
spec's reachability argument was an oracle-plus-assumption coincidence, and the
programme must treat 42 as a joint capacity-and-rate problem.

---

## H3 — At the measured effective rate, the 42 tok/s byte budget is 2.23x below the clairvoyant floor.

**Statement.** The receipt's 28.2 GB of demand for 128 outputs in 13.05 s is an
**effective** rate of 2.16 GB/s. At that rate, 42 tok/s (3.048 s per 128 outputs)
allows only **6.58 GB**. The clairvoyant floor from H2 is 14.70 GB, so the
shortfall is **2.23x** even with perfect future knowledge.

**Verified.**

```
budget   3.048 s x 2.16 GB/s = 6.58 GB
floor    14.70 GB  (H2)
deficit  14.70 / 6.58 = 2.23x
```

**What it proves.** Cache work alone cannot reach 42 on this host at this
geometry. Either bytes per emitted token must fall 2.23x (capacity, dedup,
verify width) or the effective read rate must rise 2.23x (overlap, coalescing,
R0's question), and in practice both.

**What it does not prove.** That 2.16 GB/s is the device limit. It is
bytes divided by wall, which understates a device rate that overlaps compute.
R0 exists to separate the two.

**Consequence.** Any cache idea must be scored against a 6.58 GB budget, not
the 14.63 GB the parent spec used. On that budget the only qualifying ideas are
capacity/bytes-per-token ones (C, X families); prediction-only ideas cannot
qualify no matter how accurate.

---

## H4 — Compute and read ceilings coincide at ~9.2–9.8 tok/s, which is why single-axis work looks promising and yields little.

**Statement.** Two independent ceilings computed from measured quantities land
within 3% of the measured 9.53 tok/s:

- compute: `1000 / 108.3 ms` = **9.23 tok/s** (measured target forward time);
- effective reads: `128 / (28.208 GB / 2.16 GB/s)` = **9.80 tok/s**.

The measured rate sits between them: 103.2% of the compute estimate, 97.2% of
the read estimate. 42 tok/s needs 23.8 ms/token, i.e. **4.55x** less time than
the measured 108.3 ms.

**Verified.** Both expressions are pure arithmetic over committed numbers. Their
agreement is the finding; neither is a proof of causality.

**What it proves.** The current operating point is balanced: if reads were fully
exposed, the read ceiling explains the rate; if reads were fully hidden, the
compute ceiling explains it. Both hypotheses predict ~9.5 tok/s, so the measured
rate cannot discriminate between them — and any improvement on one axis alone is
capped near 1.03x until the other moves.

**What it does not prove.** Which of the two is the true limiter. The 108.3 ms
figure may itself contain hidden read wait (the GPU command span includes the
host spin), and 2.16 GB/s may understate the device.

**Consequence.** R0 is the only experiment that breaks the tie, and it must be
run before any expensive optimisation on either axis. It also means a cache win
that removes exposed wait will show up as *compute ceiling* once reads are
hidden — the two theories predict the same ceiling, so the A/B must measure
host-step and exposed-gap counters, not just tok/s.

---

## H5 — Predictor quality is inflated by resident filtering; the bytes that can actually change residency are ≤40% precise.

**Statement.** Between 64% and 76% of raw nominations are experts already
resident, and raw precision is therefore not a cache metric. Measured on the
incremental set — candidates that are neither resident nor already in the prior
plan, i.e. the only ones that can add a hit — precision is **39.5% at k=1,
37.2% at k=2, 33.3% at k=4, 24.5% at k=10 and 16.3% at k=20**. Strict-miss byte
capture on that same incremental set is **2.2%, 4.5%, 8.9%, 18.8%, 27.4%**.

**Verified.** `miss-state-results.json`:

| k | raw candidates | removed as resident | share | incremental precision | incremental strict byte capture |
|---:|---:|---:|---:|---:|---:|
| 1 | 291,217 | 222,020 | 76.2% | 0.3954 | 2.21% |
| 2 | 564,588 | 419,809 | 74.4% | 0.3720 | 4.50% |
| 4 | 1,087,043 | 781,749 | 71.9% | 0.3328 | 8.90% |
| 10 | 2,530,503 | 1,712,487 | 67.7% | 0.2454 | 18.81% |
| 20 | 4,700,745 | 2,986,002 | 63.5% | 0.1628 | 27.41% |

**What it proves.** Any evaluation that reports raw recall or raw precision is
measuring re-nomination of resident experts, not prediction. At ≤40% precision
the incremental set is byte-negative by H1 at every k, and the best strict byte
capture reachable at k=20 is 27.4% — short of the ~77% that the 42 budget needs.

**What it does not prove.** That a better predictor cannot exceed 40% precision
on the incremental set. It sets the bar a new model must clear: **incremental
(nonresident, non-planned) strict-miss byte precision ≥ 50%** is the minimum for
a speculative byte to break even, and ≥77% is what 42 requires.

**Consequence.** This is the acceptance bar for every predictor idea in the
catalogue, and it explains why the cold-score work (24.3% recall, 64.6%
precision on its own dataset) bought roughly 11% fewer miss bytes rather than a
transformation. Measure incremental precision first; stop scoring raw recall.

---

## How the five fit together

```
H4  the system sits at two coincident ceilings ~9.5 tok/s
     |
     +-- H3  even a perfect cache is 2.23x short of the 42 byte budget at 2.16 GB/s
     +-- H2  the 42 budget was an oracle-plus-4.8GB/s coincidence (1.005x)
     +-- H1  prediction cannot lower bytes at all; it only moves them earlier
           |
           +-- H5  the only bytes that can change residency are ≤40% precise today,
                    and 42 needs ~77%
```

The programme therefore orders itself: measure exposure (R0/H4), stop buying
bytes with prediction (H1/H5), and spend effort on capacity and bytes per emitted
token (H2/H3) — with prediction used only where it saves milliseconds.
