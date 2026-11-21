# L10 — Multi-candidate verify, physicist stance

Lens L10 (multi-candidate / tree verify with the ranked candidates). Stance: **physicist** — bound first, then realisable part. Verdict: **L10 is a net-negative tok/s lever at 10.7 GB; zero surviving ideas.** Details below.

## 1. The hard bound (DERIVED from FACTS numbers)

Use the adopted frame model `wall_cycle = G + c·B`, `G = 32.73 ms` fixed GPU+host, `c = (1−f)/R = 0.699/4.84 = 0.1444 ms/MB`, `f = 0.301`, `R = 4.84 GB/s`, `B = m·τ` (MB/cycle), m = MB/token, τ = tokens/cycle (FACTS.md:128-145, :31-34). tok/s = `1000·τ/(G + c·m·τ)`.

- Today m = 472.6, τ = 2.055 (FACTS.md:14-15) → wall = 172.9 ms → **11.9 tok/s** (reproduces 12.19 within noise; model sanity check).
- **Ceiling of the pure τ lever: lim_{τ→∞} = 1000/(c·m) = 6925/472.6 = 14.65 tok/s** (DERIVED). Multi-candidate verify only moves τ. Even with *infinite* tokens per cycle and today's bytes/token it cannot reach 24.4 — it is short by a factor 24.4/14.65 = **1.67×**.
- τ is not actually unbounded: DFlash has 7 proposal positions (FACTS.md:74), so τ ≤ 8. At τ = 8 and 24.4 tok/s the required bytes/token is `(1000·8/24.4 − G)/(c·8) = 255.4 MB/token` (DERIVED) — a **−46% bytes/token cut** that L10 does not supply. Even hiding all fixed time (h=1) does not rescue more rows (see §3).

**Conclusion 1:** L10 alone is mathematically incapable of 2×; it can matter only as a small τ *top-up* after another lens has cut bytes/token to ≤~255 MB.

## 2. The two curves L10 asked for, measured on saved data

### 2a. Expert-union cost of sibling rows — MEASURED (offline, routes.jsonl)
`spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (28,416 route records; 8 rows × 10 routed experts + sentinel 512; active row seeded, siblings added in index order; distinct expert ids per layer). Script output reproduced above in this session.

| rows verified k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| union experts/layer U(k) | 10.0 | 16.7 | 22.1 | 27.1 | 31.7 | 35.8 | 39.8 | 43.3 |
| marginal new experts | — | 6.65 | 5.46 | 4.98 | 4.57 | 4.14 | 3.95 | 3.59 |

Sibling rows are correlated (mean |active∩sibling| = 2.17/10 vs ~0.2 expected by chance), but the union still grows ~4.3× from 1→8 rows. Critical for the "only-if-resident" escape: **active row experts are 100% resident; sibling-row experts are 71.9% non-resident** (inverse == kNoSlot; MEASURED from same file). Adding rows therefore buys ~72% brand-new reads per sibling expert in the current arena.

### 2b. τ vs rows — MEASURED (FACTS.md:29)
@15 GB live sweep: prod 2.28 rows → τ 1.93, cycle 112 ms, 14.63 tok/s; all-rows 7.97 → τ 2.38, cycle 237 ms, 9.02 tok/s. τ elasticity α = ln(2.38/1.93)/ln(7.97/2.28) = **0.17** (DERIVED). Bytes/cycle elasticity from §2a, β = ln(43.3/18.3)/ln(8/2.3) = **0.69** (DERIVED).

## 3. Why more rows lose — the exactness-independent condition

tok/s rises with rows only if the τ elasticity beats the byte elasticity by the SSD-time fraction:

`α/β > cB/(G+cB) ≈ 0.81` (DERIVED from FACTS.md:14-15, :128-145).

Here α/β = 0.17/0.69 = **0.25**, a factor ~3.3 short. Feeding §2a union growth into the frame model (B(k) ∝ U(k), τ(k) = 2.055·(k/2.3)^0.17, anchored so k=2.3 reproduces today) gives:

| rows k | 2.3 (today) | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| B (MB/cycle) | 971 | 1174 | 1439 | 1901 | 2301 |
| τ | 2.055 | 2.150 | 2.258 | 2.419 | 2.540 |
| tok/s | **11.9** | 10.6 | 9.4 | 7.9 | 7.0 |

(bytes/token nearly doubles, 472→907 MB, at k=8). Direction is confirmed by the real @15 GB sweep (14.63 → 9.02 tok/s when rows go 2.28 → 7.97). Hiding all fixed time (h=1) at k=8 still gives only 2540/(0.1444·2301) = **7.6 tok/s**. **Adding candidate rows is strongly negative, not marginal.** (The τ(1) end of the curve is a 2-point extrapolation — GUESS — but the sign is proven by the live sweep and is all that is needed.)

## 4. Realisable part — none; the single condition that would revive it, and why data kills it

The only way L10 helps is if the extra rows' experts are **already resident**, so U(k) grows without new reads (β→0) and α/β > 0.81 becomes satisfiable. Test: sibling experts are 71.9% non-resident (§2a); the independent `33-resident-row-gate` study found a full row resident in only 5/43 eligible cycles at layer 0 and **0 at L≥1**, routing-table recall 0.28–0.40, oracle τ ceiling +2.9% (< +5% gate) (F8a-a.md:92). So the revival condition is false at 10.7 GB. Rerouting drafts to resident experts (32-V2) is NO-GO: 87.1% of demand misses are draft-row-only experts and the trace lacks candidate logits/margins/accept flags (F8a-a.md:91).

**Conclusion 2:** there is no exact, memory-neutral configuration of multi-candidate verify that raises tok/s here. The realisable contribution of this lens is *informational*: it fixes L10's ceiling at 14.65 tok/s and supplies the U(k) penalty curve that the stack forecast must apply to any width change.

## 5. Dead-list check (all realisable variants already killed with numbers)

- More rows / sampled cap: KILL — all-rows cycle 237 vs 112 ms, τ 2.38 vs 1.93, 9.02 vs 14.63 tok/s; cap 3–8 non-binding (F8a-a.md:89; FACTS.md:29).
- Fewer/fixed rows: KILL — fixed3 13.37 vs 14.26 tok/s (−6.3%), MB/cycle +27%, τ +6% but cycle +21 ms (F8a-a.md:90); truncation beyond cap +0%, K=2 loses τ (F8a-a.md:44, :88).
- Resident-row gate: KILL (F8a-a.md:92). Cache-aware candidate rescoring / residency-biased draft: KILL, ≤~2% ceiling and fields absent (F8a-c.md:33). Wavefront verify ≤2%/6.3% ceiling (F8a-a.md:19). Unconditional tree verify / free-rider branches +1–5% (F8a-b.md:35). Price rows by predicted new experts: predictor family dead (F8a-a.md:71). Skip-unverified-rows' reads: already in engine (F8a-a.md:73).
- No changed condition exists: the 10.7 GB config has the same 7 positions, same ranked candidates, and a smaller arena than the 15 GB kills — strictly *worse* for this lens.

## 6. Idea records

**Surviving ideas: 0.** Every mechanism in this lens is either (a) bounded below the 2× target by the τ ceiling (§1), (b) net-negative because the expert-union grows ~4× faster than τ relative to the SSD-time threshold (§3, MEASURED U(k) + live τ sweep), or (c) already killed with live/offline numbers and no changed condition (§5). The coordinator should not book any L10 gain in the stack forecast; it should carry the U(k) penalty curve as a constraint on L12/L13/L14 (any proposal that increases rows must pay the union cost measured in §2a).

Cheapest offline test if the frame ever changes (e.g. bytes/token falls below 255): re-run the §2a union script against the same routes.jsonl and feed U(k) into `model/speed_model.py`; no model load needed. Confidence: **high** in the kill (bound is analytic, union is MEASURED on 28,416 records, direction confirmed by a live sweep); the only GUESS is the τ(1) endpoint, which does not affect the sign.
