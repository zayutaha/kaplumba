# Spec 78 — offline acceptance-ceiling audit (worker report, 2026-11-22)

**Read-only.** No model load, no build, no engine edit, no git write. Data:
`~/.kaplumba/data/draft-proofreader/`. Scripts: `bench/`. Raw numbers: `bench/audit_results.json`.

**Labels.** `M` = MEASURED (value read from a file, path:offset/line cited); `D` = DERIVED
(arithmetic on M numbers, formula stated); `G` = GUESS (estimate, no measurement). Every
number below carries one of these.

---

## 0. VERDICT (leads, as required)

> **0.95 is *just barely* reachable inside the current 16-candidate support — but only by
> making the drafter's probabilities almost exactly match the verifier's, which is a
> training problem, not a knob.**
>
> - The best possible q on those 16 candidates gives sampled acceptance **α₁ = 0.9599 ± 0.0031**
>   (`D`, support ceiling). The 0.95 bar clears by **0.0099, only 3.2 bootstrap SE** — no room
>   for error.
> - A perfect *mode* guesser (one hot on the verifier's most likely token) caps at
>   **α₁ = 0.902** (`D`), *below* 0.95. Mode-seeking cannot get there.
> - Today's q gives **α₁ = 0.7132 ± 0.0066** (`D`). The missing **0.2467** (`D`) is **99.2 %
>   content** (wrong token probabilities, needs training) and **0.8 % calibration**
>   (a fitted inference-only transform buys **+0.0021**, `D`, not significant vs its SE).
> - Ledger (`M` constants): today **≈10.1 tok/s** at K=2; support ceiling **≈14.4 tok/s** at
>   K=5; mode ceiling ≈12.5–13.4; calibration ≈10.1 (`D`). All are **lower bounds** because the
>   dump only supports positions j=1–4 (§1).
>
> Practical reading, no jargon: the model's shortlist of 16 next-word guesses already
> contains almost all of the verifier's probability mass, so there is no hard wall at 16.
> But today's *bet sizing* across that shortlist is far off, and re-scaling the bets
> (calibration) fixes almost none of it. Closing the gap means teaching the drafter the
> verifier's full distribution, then widening the verify window to cash it in.

---

## 1. Data, join, and valid-cycle counts (R1)

**MEASURED inputs.**
- `index.json:9-15,21-30`: `SPDF` chunk, `record_bytes 25880`, `topk 32`, `decode_records 6275`;
  `draft_reference.bin` (`SPDR`), 3154 cycles, 7 positions × 16 candidates, `record_bytes 1364`.
- `chunk-00000.bin`: header 64 B, then 6275 × 25880 B. Per-record fields (offsets per
  `spec/21…/tools/analyze.py:19-21`): `req`@0 u8, `pos`@8 u8, `tok`@16 u4, `stage`@20 u2,
  target top-32 ids `@25624` (32×u4), target post-filter p `@25752` (32×f4). Verified: p sums
  to 1.0 on every sampled record (`M`, `bench/explore2.py` output "p1 sum min/max 1.0/1.0").
- `draft_reference.bin`: header 64 B, then 3154 × 1364 B. Per record (layout per
  `spec/68…/tools/verify_dump.py:141-145`): `req`@0 u8, `apos`@8 u8, `cand_cnt`@16 u4 (=112),
  candidates `@20` (7×16 u4), **raw logits** `l` `@468` (7×16 f4), **today's post-filter q**
  `@916` (7×16 f4). Verified: q sums to 1.0 on every row (`M`, `bench/explore2.py`
  "q sums min/max 0.9999999/1.0000001"); candidate 0 is `argmax l` on **22078/22078** rows
  (`M`, `bench/explore2.py`), i.e. candidates are ordered by raw logit rank, **not** by q.

**The join (`D`).** Sort cycles within each request by `apos`. For cycle *i*, its committed
length is `gap = apos(i+1) − apos(i)` (last cycle: count consecutive committed records at
`apos+1, apos+2, …`). MEASURED gap histogram (`bench/audit_results.json → join.gap_histogram`):

```text
gap (tokens committed in cycle):  1     2     3     4    5    6    7
cycles:                        1177  1188   453   336    0    0    0
```

A cycle reaches position *j* iff `gap ≥ j`: then positions 1..j−1 were verified under the
drafted prefix, so the stored p at `(req, apos+j)` is the target distribution *after* that
prefix. This is the R1 filter. Valid cycles per position (`D`, same JSON key `reach_gap_ge_j`):

| j | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| valid cycles | 3154 | 1977 | 789 | 336 | **0** | **0** | **0** |

**Limitation (`M`).** The dump is sampled with adaptive verify rows (`collect.py:45,171`), so a
cycle commits at most **4** tokens. Positions 5–7 of the draft block are never verified
*in that cycle*; their p records come from later cycles. There is therefore **no R1-valid
data for j=5–7**. §3 reports a relaxed diagnostic for those positions, explicitly not R1-valid.
A separate check (`bench/explore5.py`) confirms that when `gap ≥ 2`, the committed token at
`apos+1` equals `argmax q` at position 1 on **1935/1977 = 97.9 %** (`M`) of cycles — i.e. `gap`
really does track acceptance of the earlier drafted tokens.

**Overlap (`D`).** For a valid (q, p) pair, `p(x)=0` off the verifier's top-32, so
`α = Σ_x min(q(x), p(x)) = Σ_{x∈cand} min(q(x), p(x)) = 1 − TV(p,q)`. `miss = 1 − Σ_{x∈cand} p(x)`
is verifier mass on tokens outside the 16-candidate shortlist — unattainable at fixed support.

---

## 2. Today's acceptance and the live cross-check (R2)

All `D` from `bench/audit_results.json → R2`, bootstrap `B=2000`, seed 0 (SE = SD of resampled means).

| j | n | α_j (strict, R1) | bootstrap SE | α_j (all cycles, relaxed) |
|---|---|---|---|---|
| 1 | 3154 | **0.7132** | 0.0066 | 0.7132 |
| 2 | 1977 | **0.6433** | 0.0094 | 0.5034 |
| 3 | 789 | **0.6972** | 0.0138 | 0.3646 |
| 4 | 336 | **0.7760** | 0.0201 | 0.2582 |
| 5 | 0 | — | — | 0.2084 |
| 6 | 0 | — | — | 0.1684 |
| 7 | 0 | — | — | 0.1331 |

The relaxed column collapses from position 2 onward because p there is often computed after a
*different* cycle's committed prefix — exactly the contamination R1's filter removes.

**Cross-check against spec 76** (`M`: `76…/evidence/report.md:17-18`: sampled survival
0.760 / 0.495 / 0.322 / 0.230; conditional α 0.76 / 0.65 / 0.65 / 0.71; greedy α1 0.755):

```text
                    j=1      j=2      j=3      j=4
dump α_j (D)       0.7132   0.6433   0.6972   0.7760
dump survival Π    0.7132   0.4587   0.3198   0.2482
live survival (M)  0.760    0.495    0.322    0.230
live conditional   0.760    0.6513   0.6505   0.71
```

**Explanation of the gap (`D`/`G`).** Conditional α₂/α₃ agree within 0.01–0.05; the whole α₁
difference is 0.760 − 0.713 = **0.047** (`D`). Three causes, in likely order of size:
1. **Different populations (`G`, dominant).** The dump is 19 requests / 6275 decode tokens
   collected with a fixed preset (`collect.py:78-85`, adaptive rows, `M`: `collect.py:45,171`);
   the live numbers are a forced-K=8 sweep over 153 of 481 cycles with a trace cap
   (`M`: `76…/report.md:25-26`). Sampling noise alone cannot explain 0.047 — it is 7 SE here
   (`D`) — so this is a population/setting difference, not a measurement error.
2. **Cycle-length survival is not acceptance survival (`D`).** `P(gap≥2)=0.6268`,
   `P(gap≥3)=0.2502`, `P(gap≥4)=0.1065` (`D`, `bench/explore5.py`), well below live survival,
   because adaptive row budgets also truncate cycles. So `gap` must not be read as a survival
   curve; only as a reach filter.
3. **Support truncation (`D`).** q is stored over top-16 and p over top-32; overlap outside
   those sets is unmeasured. §3's support ceiling shows **4.0 %** (`D`) of p mass sits outside
   the 16 candidates.

---

## 3. Ceilings per position (R3)

All `D`. `α` numbers are means; SE are bootstrap (`B=2000`, seed 0). Source:
`bench/audit_results.json → R3`.

| j | n | (a) support ceiling | (b) mode, within 16 | (b) mode, any token | (c) calibration, held-out | today (same test half) |
|---|---|---|---|---|---|---|
| 1 | 3154 | **0.9599 ± 0.0031** | 0.8778 | **0.9021** | 0.7135 | 0.7114 |
| 2 | 1977 | 0.9128 ± 0.0055 | 0.8442 | 0.8980 | 0.6528 | 0.6528 |
| 3 | 789 | 0.9340 ± 0.0079 | 0.8695 | 0.9112 | 0.6933 | 0.6939 |
| 4 | 336 | 0.9384 ± 0.0118 | 0.8994 | 0.9372 | 0.7959 | 0.7939 |
| 5–7 | 0 | no R1-valid data | — | — | — | — |

**(a) Support ceiling — formula proof (`D`).** Set `q′(x)=p(x)/Z` on the 16 candidates,
`Z=Σ_{x∈cand}p(x)`. Since `Z≤1`, `q′(x)≥p(x)`, so `α=Σ min(q′,p)=Σ_{x∈cand}p(x)=Z`.
The ceiling is simply the verifier probability mass covered by the 16 candidates. At j=1 it is
**0.9599** (`D`): the shortlist covers 96 % of p, leaving a hard 4.0 % loss.

**(b) Mode ceiling (`D`).** One-hot on `argmax p` gives `α = max p`. Within the 16 candidates:
0.8778 at j=1 (`D`); over the full stored top-32: 0.9021 (`D`). Both **< 0.95** — a mode
seeker cannot reach the goal. This matches spec 77's independent "mean target top-1 p = 0.906"
ceiling (`M`: `77…/report.md:37`).

**(c) Calibration (`D`).** Fitted per position on a random half of valid cycles, scored on the
other half. Family search: `q^γ` mixed with uniform/16 by weight `w`, **or** temperature `T` of
the stored raw logits `l` mixed with today's q by `w`. Best held-out gains:
j1 `logit T=0.5, w=0.75` → +0.0021; j2 `T=0.3, w=0` → +0.0000; j3 `γ=0.75, w=1` → −0.0005;
j4 `γ=1.5, w=1` → +0.0019 (`D`). **No significant gain anywhere**: all |Δ| < 0.003, well under
the ~0.005 paired SE. Why: 71.5 % of q rows and 72.3 % of p rows at j=1 are already one-hot
(`M`, `bench/explore3.py`), and a power/uniform transform cannot move a one-hot distribution.
The error is *which token* gets the mass, not the shape of the mass.

**(d) Conditioning split (`D`).** Among R1-valid cycles, "earlier drafted tokens equal
`argmax q`" means the committed token at every earlier position matched the drafter's own
top choice.

| j | n match | α when match | n mismatch | α when mismatch |
|---|---|---|---|---|
| 1 | 3154 (vacuous) | 0.7132 | 0 | — |
| 2 | 1935 | 0.6479 ± 0.0095 | 42 | 0.4288 ± 0.0605 |
| 3 | 782 | 0.6952 ± 0.0143 | 7 | 0.9184 ± 0.0510 (n too small) |
| 4 | 333 | 0.7740 ± 0.0199 | 3 | 1.000 (n too small) |

At j=2, a mismatch earlier in the block costs **0.219** α (`D`) — a real conditioning effect,
but it occurs in only 42/1977 = 2.1 % (`D`) of valid cycles, so it explains at most
~0.005 of the j=2 mean. The j=3–4 mismatch cells have n ≤ 7 and are noise.

**Relaxed diagnostic for j=5–7 (`D`, NOT R1-valid; `bench/audit_results.json → R3_relaxed_diagnostic_j5_7`):**

| j | n | today | support ceiling | mode within 16 |
|---|---|---|---|---|
| 5 | 3119 | 0.2084 | 0.5887 | 0.5649 |
| 6 | 3111 | 0.1684 | 0.5362 | 0.5151 |
| 7 | 3100 | 0.1331 | 0.5057 | 0.4884 |

Even with perfect q on 16 candidates, positions 5–7 are far below 0.95 (`D`) — but these
pairs are prefix-contaminated, so this is a direction, not a measurement.

---

## 4. Sabotage (R4)

`D`; `bench/audit_results.json → R4_sabotage_shuffle_p`. Shuffle p **across cycles by token
identity**: for valid cycle *i*, score its q against donor cycle `perm[i]`'s p map, looked up
on cycle *i*'s candidate token ids (permutation seed 0). Simply permuting the `pv` matrix is
**wrong** — its columns are rank-aligned (candidate 0 = `argmax l` on every row), so both q and
p concentrate on rank 0 and the "shuffle" only drops α from 0.713 to 0.638 (`M`, observed in
`bench/audit_results.json` before the fix; recorded here as a negative result).

| j | today | shuffled p | collapse |
|---|---|---|---|
| 1 | 0.7132 | **0.0047 ± 0.0011** | −99.3 % |
| 2 | 0.6433 | **0.0074 ± 0.0018** | −98.8 % |
| 3 | 0.6972 | **0.0115 ± 0.0035** | −98.4 % |
| 4 | 0.7760 | **0.0224 ± 0.0079** | −97.1 % |

**α collapses (`D`).** The measurement is sensitive to the q–p token correspondence, not to a
rank-position artifact.

---

## 5. Verdict detail and tok/s (R5)

**Ledger** (`M` constants, `77…/report.md:15-17`; `M` fit, `76…/report.md:19`):
`tok/s = τ·1000 / ((222 + 196·K)/4.25 + 25.3)`, with `τ(K) = 1 + Σ_{j=1}^{K−1} Π_{i=1}^{j} α_i`
(`D`, K rows → K−1 proposals). α series come from §2/§3 (j=1..4 only), so K ≤ 5.

| ceiling | α₁ | α₂ | α₃ | α₄ | best K | τ | ms/cycle | **tok/s** |
|---|---|---|---|---|---|---|---|---|
| today | 0.7132 | 0.6433 | 0.6972 | 0.7760 | 2 | 1.713 | 169.8 | **10.09** |
| (c) calibration, held-out | 0.7135 | 0.6528 | 0.6933 | 0.7959 | 3 | 2.179 | 215.9 | **10.10** |
| (a) support | 0.9599 | 0.9128 | 0.9340 | 0.9384 | 5 | 4.422 | 308.1 | **14.35** |
| (b) mode within 16 | 0.8778 | 0.8442 | 0.8695 | 0.8994 | 5 | 3.843 | 308.1 | **12.47** |
| (b) mode any token | 0.9021 | 0.8980 | 0.9112 | 0.9372 | 5 | 4.142 | 308.1 | **13.44** |

All tok/s are `D`. Full K=1..5 tables: `bench/audit_results.json → R5.per_ceiling_ledger`.

**Answers (`D`).**
1. **Is 0.95 reachable within the 16-candidate support?** **Yes, but only just.** Support
   ceiling at j=1 is **0.9599 ± 0.0031**, clearing 0.95 by 0.0099 (3.2 SE). It requires q to
   match p almost exactly *on the shortlist*; any imperfection eats the 0.01 margin. Mode-only
   (0.902) cannot get there. Raising the candidate count would add headroom but is outside this
   audit.
2. **Calibration vs content.** Total gap 0.9599 − 0.7132 = **0.2467**. Fitted held-out
   calibration recovers **+0.0021** (0.8 %); **0.2446 (99.2 %) is content** — which tokens get
   probability, requiring a distributional (KL/T²) training objective, not an inference flag.
   This corroborates spec 77 §3.3 stage 1 (`M`: `77…/report.md:188-190`): stage 1 does **not**
   kill the idea — but it says the win must come from training q, and the margin is thin.
3. **tok/s.** At best K: today **10.09**, calibration **10.10** (no free win), mode
   **12.47–13.44**, support ceiling **14.35** (`D`). The 25 tps goal is not in this ledger's
   reach even with a perfect 16-candidate q (`M` ceiling: spec 76 `report.md:20` gives ~21.7
   model tok/s as K→∞ at flat 10.7 GB). These numbers are **lower bounds** because α for j=5–7
   is unavailable, so K is capped at 5.

---

## 6. Caveats / handover

- **R1 data ceiling:** strictly only j=1–4 are measurable (adaptive cycles commit ≤4 tokens).
  Any coordinator re-run should check `join.reach_gap_ge_j` first; if it still shows 0 for
  j=5–7, the relaxed numbers in §3 are the only ones available and must stay labelled as such.
- **q ordering:** candidate index = raw-logit rank, not q rank (`argmax q` differs from
  candidate 0 on 22078 − 12371 = 9707 / 22078 = 44.0 % of rows, `M`: `bench/explore2.py`).
  Never assume `c[t][0]` is the proposal token.
- **Bootstrap / split determinism:** one shared `numpy.default_rng(0)` drives bootstrap,
  calibration split and sabotage permutation; results reproduce exactly on re-run.
- **Sabotage trap:** record `pv` columns are rank-aligned; a row-permutation of `pv` is not a
  real shuffle (§4).
- **numpy under `python3 -I`:** `-I` drops the user site-packages dir; scripts insert
  `/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages` explicitly.
- **No GUESS numbers** were needed for R1–R4; the one `G` label in §2 is a causal attribution
  (population difference) for the α₁ gap, not a fabricated measurement.

**Reproduce (`python3 -I`):**
```bash
cd /Users/zayaantaha/.kaplumba/dev/wt-78
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/audit.py \
    spec/ideas-25tps/78-drafter-tv-audit/bench/audit_results.json
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/explore.py
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/explore2.py
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/explore3.py
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/explore4.py
python3 -I spec/ideas-25tps/78-drafter-tv-audit/bench/explore5.py
```
