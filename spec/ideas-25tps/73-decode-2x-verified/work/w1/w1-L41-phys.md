# L41 — sampling preset → acceptance / τ — physicist stance

**Verdict: ZERO new ideas survive. The lens is bounded far below 24.4 tok/s, and every exact lever in it is already on the dead list. Realisable part ≤ +0.6% (12.19 → 12.26 tok/s), inside noise.**

Scope: preset is FIXED (T 0.7 / top_p 0.8 / top_k 20 / presence 1.5, `nothink`) — `30-verify-rows-sweep/evidence/sweep.md:5`. Exactness + user decision 19/20 (no drafter retraining, no sampler change) mean p and q cannot be altered. The only free variable is how many verified rows / accepted drafts we commit per cycle (τ) and how accurately the verify budget picks them.

---

## BOUND 1 — τ required for 24.4 is unreachable for this drafter

From the adopted frame (`FACTS.md:131-132`): `wall = G + B(1−f)/R`, `tok/s = 1000·τ/wall`.
Anchored on BASE `wall = 168.2 ms/cycle`, `τ = 2.055`, `tok/s = 12.19` (`FACTS.md:15,12`):

```
τ_need = 24.4 × 168.2 / 1000 = 4.104        (DERIVED; have 2.055, need ×2.0)
```

Ceilings on τ from saved data:
- Oracle point-mass draft (always proposes the target mode): τ(R=4) ≤ **3.47** (`splash-drafter-postmortem/evidence/postmortem.md:66`) — an *upper bound*, not a forecast, and it needs a better drafter (banned).
- Forced all-rows at 15 GB: 7.97 rows → τ only **2.38**, at 237.3 ms/cycle (`30-verify-rows-sweep/evidence/sweep.md:26`). Acceptance decays hard after position 3 (offline 0.74–0.82 / 0.54–0.62 / 0.30–0.40, postmortem.md:10,19) because the parallel block drafter cannot see its own drafted tokens (structural, postmortem.md:5, Q5). Even 8 rows buy +0.45 τ.

So τ_max ≈ 2.4–3.0 < 4.10. **L41 alone cannot reach 24.4 at any row count.**

## BOUND 2 — at fixed bytes, τ is capped by the row count (~2.3)

Implied accept probability per verified row at BASE:
`(τ−1)/(rows−1) = (2.055−1)/(2.3−1) = 0.812` (`FACTS.md:15`). τ ≤ rows, because one verified row commits at most one token. Perfect acceptance at today's budget:

```
τ_max@fixedbytes = rows = 2.30  →  tok/s = 1000×2.30/168.2 = 13.67  (+11.9% ceiling)
```

Even a *perfect* drafter at today's ~2.3 rows yields **13.7 tok/s**, not 24.4. The ~0.19 headroom above today is the entire fixed-byte budget of this lens.

## BOUND 3 — buying τ with rows has a NEGATIVE marginal tok/s

Spec-30 sweep, 2.28 → 7.97 rows (`sweep.md:21,26`):

```
dτ/drow = (2.38−1.93)/(7.97−2.28) = +0.079
dcycle/drow = (237.3−112.4)/(7.97−2.28) = +22.0 ms
demand/row = +76.7 MB/cycle
```

Marginal tok/s at BASE (substituting these slopes into `tok/s = 1000τ/wall`):

```
d(tok/s)/drow ∝ 0.079×168.2 − 2.055×22.0 = 13.3 − 45.2 = −31.8   → NEGATIVE  (DERIVED)
```

Reaching τ_need=4.10 needs ≈4.82 rows; linear cycle ≈224 ms → **18.4 tok/s**, i.e. worse than doing nothing. At 10.7 GB the penalty is steeper than at 15 GB because bytes/cycle are already 971 MB (`FACTS.md:15`) and the SSD is the binding resource. This is the same effect the coordinator already recorded as "rows are expensive; τ grows slowly" (`FACTS.md:29`) and D23's half-realised gain (`FACTS.md:26`).

---

## The realisable part — every exact lever is already killed

| exact lever (fixed preset) | measured effect | source / dead-list |
|---|---|---|
| Align draft q to sampler (apply presence 1.5 on output tokens) | τ 2.4697 → 2.4841 = **+0.6%** → 12.26 tok/s | `ideas-25tps/21-drafter-sampler-alignment/report.md:13-17`; KILL at `ideas-25tps/README.md:24`, `FACTS.md:115` |
| Presence penalty on the draft online | acceptance **0.550 → 0.508** (worse); 13.76/13.78 → 13.34/13.50 | `spec/splash-sampled-tgs/implementation_notes.md:202-211`; KILL `FACTS.md:115` |
| Bonus-token / warm-seed cold cycles | τ +0.0026 = **+0.1%** upper bound → 12.20 tok/s | `21/report.md:38-42` |
| Dynamic block length (theta sweep) | τ falls monotonically 2.484 → 2.349 | `21/report.md:24-32`; KILL |
| Verify rows cap / fixed_high / all-rows | all arms 14.0–14.6 = noise; all-rows **−38%** tg/s | `30-verify-rows-sweep/evidence/sweep.md:81-83`; `FACTS.md:119` |
| Temperature sharpening / top-k change | no knob (MATCH_SAMPLER already applies temp/top-k/top-p/min-p); top-k change is a quality waiver | `FACTS.md:119`; spec73 non-goals |

Net realisable from L41: **≤ +0.6% (≈12.26 tok/s), within the ±0.2–1.0 cross-run spread** (`FACTS.md:12`). Zero of it is a new, non-dead idea.

---

## Conditional note (belongs to L10/L12, not a new L41 idea)

The only physical way to raise τ without buying rows is to raise acceptance *per verified row* — i.e. multi-candidate verify where one row tests several ranked candidates from the existing top-16 (`FACTS.md:73-75`; user decision 20 explicitly ALLOWS this). Acceptance for a set is Σmin(p,q) over the set, so it rises with candidate count at fixed row cost. That is L10's mechanism and must carry its own byte-union cost from `routes.jsonl`; it is not a sampler-preset change and I do not claim it here. Its ceiling is still bounded by BOUND 2 unless row count changes, so it cannot by itself reach 24.4 either.

**Dead-list check (required by WORKER-RULES §7):** closest kills are R21 drafter-sampler-alignment (`README.md:24`, `FACTS.md:115`) and verify-width sweep (`FACTS.md:119`, `sweep.md:83`). No changed condition exists at 10.7 GB that invalidates them — if anything the smaller arena makes row cost higher, strengthening the kills. No re-proposal.

**Cheapest offline test that would change this verdict:** none within L41. The only test that would move the bound is a drafter that raises acceptance at fixed rows, which is explicitly banned (user decision 19). Without that rule-bend, L41 is a hard KILL.
