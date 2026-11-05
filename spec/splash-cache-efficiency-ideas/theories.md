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

---

## Live amendment (2026-11-05): T1 oracle proxy, and the refutation of H4

T1's exact control (pin the next block's routed set one block early) needs the
whole 52.8 GB expert set, which cannot be held on this host. The proxy used
instead is a prompt whose output is one repeated token: routing repeats, so the
hit rate and draft acceptance approach their maxima without any code change.
Five requests ran in one native process (`evidence/t1-oracle-proxy-20261105/`):
prose 128, prose 128 again, repetition 256, repetition 512, prose 128 again.

| Request | tok/s | tok/cycle | draft acceptance | hit rate | MB/token | MB/cycle | cycle ms | GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose, cold | 9.6 | 2.2 | 71.9% | 70.77% | 226.5 | 546.9 | 249.6 | 2.19 |
| prose, warm prefix | 10.0 | 2.3 | 79.5% | 70.01% | 218.1 | 558.3 | 253.7 | 2.20 |
| repetition 256 | **49.9** | 8.0 | 100% | 88.19% | 38.1 | 304.4 | 158.9 | 1.92 |
| repetition 512 | **56.4** | 7.8 | 97.7% | 90.94% | 30.4 | 238.9 | 138.2 | 1.73 |
| prose after repetition | 6.0 | 2.6 | 29.3% | 67.17% | 433.2 | 1,108.9 | 420.4 | 2.64 |

**H4 is refuted as stated.** `1000 / 108.3 ms` was not an independent compute
ceiling; it was the measured cycle time restated. The same binary and cache ran
8-row cycles in 138–159 ms and sustained **49.9–56.4 tok/s**, so the compute
ceiling is at least 56 tok/s. The wall is not compute.

**H2 and H3 are confirmed and sharpened.** Every cycle is priced by its demand
bytes at 1.7–2.6 GB/s: prose 546.9 MB / 249.6 ms = 2.19 GB/s; repetition
304.4 MB / 158.9 ms = 1.92 GB/s. Rate is therefore
`tokens_per_cycle × 2.16 / (GB per cycle)`. The binding quantity is **bytes per
emitted token**, which is 226.5 MB on prose.

**The live prose bound.** At the measured 70.77% hit rate and the committed
clairvoyant 85.4%, prose falls to `226.5 × 0.146 / 0.2923 = 113.1 MB/token`,
which is **19.1 tok/s** at 2.16 GB/s. 42 tok/s allows 51.4 MB/token, i.e. a
**93.4% hit rate**; 47 allows 46.0 MB/token, i.e. **94.1%**. The clairvoyant
cache is 8 points short of the 42 requirement at 4,385 slots.

**Why wider verification does not escape it.** Prose already accepts 71.9–79.5%
of the proposals it drafts, but the online budget drafts only 1.7 rows per cycle
because each extra row adds ~300 MB of reads. Forcing width 8 was measured at
4.9 tok/s in the parent spec, and the byte arithmetic predicts it: prose rows
share few experts, so bytes grow almost linearly with rows while tokens grow
only with accepted rows.

**A3 adds a separate, real finding.** After the repetition workload, prose fell
from 9.6 to **6.0 tok/s** and rose to 433.2 MB/token: the repeat's hot set
polluted the arena. A scan-resistant admission policy is worth roughly 1.6x on
mixed workloads, not the 4.4x that 42 requires.

**What the proxy does not prove.** It is a 5-request diagnostic, not the 1,024+
token acceptance gate; it used one prose prompt and logical source counters, not
physical I/O; and the host was already carrying ~5.1 GB of swap from earlier
work. It does prove the direction and the bound: on prose, no cache, policy, or
prefetch change under the standing restrictions can reach 42–47 tok/s, because
the required hit rate exceeds the clairvoyant bound. The remaining paths are
outside those restrictions: fewer bits per expert (re-quantization), fewer
routed experts (router change), or a workload with route overlap.

### Five-theory live matrix (2026-11-05)

Seven arms, one server process each, all in
`evidence/t2-five-theory-matrix-20261105/`:

| Arm | Theory | tok/s | tok/cycle | hit | MB/token | prefetch GB | unused GB |
|---|---|---:|---:|---:|---:|---:|---:|
| read-ahead off | H1 | 9.2 | 2.3 | 70.0% | 251.3 | 0.00 | 0.00 |
| read-ahead bounded:1 | H1 | 9.4 | 2.3 | 69.5% | 231.6 | 5.78 | 1.90 |
| read-ahead bounded:2 | H1 | 9.8 | 2.3 | 70.1% | 224.4 | 5.71 | 1.89 |
| target-only prose | H4 | 8.8 | 1.0 | 75.4% | 182.1 | 10.62 | 4.19 |
| target-only repetition | H4 | 18.2 | 1.0 | 96.1% | 31.9 | 17.45 | 15.78 |
| predictor off | H5 | 9.8 | 2.3 | 70.6% | 221.6 | 5.55 | 1.89 |
| predictor on (12 experts, 256 MiB) | H5 | 9.4 | 2.3 | 70.0% | 236.3 | 5.65 | 3.73 |

**H1 confirmed.** Total traffic is demand + prefetch: 32.17 GB off, 35.42 GB at
bounded:1 (+10.1%), 34.43 GB at bounded:2 (+7.0%). Speed moved 9.2 → 9.4 →
9.8 tok/s, inside the host's noise band. At 96.1% hit the arm prefetched
17.45 GB and used 1.67 GB: **90.4% waste**.

**H2/H3 confirmed.** No arm exceeded 2.33 GB/s effective; 4.8 GB/s was never
observed. Prose is 251.3 MB/token at 2.33 GB/s, 4.9x over the 6.58 GB budget at
2.16 GB/s, and still 2.23x over the 14.70 GB clairvoyant floor.

**H4 replaced.** Target-only prices the compute floor at 54.9 ms/token at width
1 (18.2 tok/s) and 17.3–19.9 ms/token at width 8 (49.9–56.4 tok/s). Compute
amortizes ~3.1x across rows; there is no fixed 9.2 tok/s compute ceiling. Prose
is read-priced; the binding quantity is bytes per emitted token.

**H5 confirmed, negatively.** Versus the pred-off control in the same build, the
live predictor added 1.84 GB of unused prefetch (1.89 → 3.73 GB), left the hit
rate at 70.0% vs 70.6%, and did not improve 9.4 vs 9.8 tok/s. Its nominations
converted to waste, not hits. Keep it disabled until incremental precision
clears 50% offline.

**Consequence for the programme.** H1 and H5 say prediction buys no bytes; H2
and H3 say the byte budget cannot be met at 4,385 slots; H4 says compute can
sustain the target when routes overlap. The only prose paths left are outside
the standing restrictions (bits per expert, routed experts, read path). The
only in-scope cache work left with a measured payoff is scan-resistant
admission, worth ~1.6x on mixed workloads (prose fell 9.6 → 6.0 tok/s after a
repetition workload; 433.2 MB/token).
