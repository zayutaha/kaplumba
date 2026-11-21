# L15 (near-deterministic tokens verified cheaply) — physicist bounds

**Headline (DERIVED from FACTS + one offline MEASURED parse): L15 cannot contribute materially to 2x. Absolute ceiling ≈ 14.1 tok/s (+16%) under an impossible "all rejected-row bytes vanish" assumption; realisable ≈ 0 to +1%. 24.4 tok/s needs +100%. Worse, the lens premise is backwards: near-deterministic tokens are already the cheapest ones to verify (they are the accepted ones), so the bytes this lens targets do not exist. Report = 0 idea records.**

## 1. Upper bound from FACTS numbers (DERIVED)

All inputs are FACTS.md lines; arithmetic is mine and labelled.

- BASE: 472.6 MB/token (FACTS.md:14), τ = 2.055 tok/cycle (FACTS.md:15), B = 971 MB/cycle (FACTS.md:15), 81.85 ms/token (FACTS.md:14), 168.2 ms/cycle (FACTS.md:15).
- Acceptance = 704 accepted / 875 drafted = **80.46%**, so **19.54% of drafted rows are rejected** (FACTS.md:13; DERIVED). Rejected rows produce expert reads and compute that are thrown away (FACTS.md:79).
- The **most generous possible** interpretation of "verify near-deterministic tokens cheaply" is: eliminate *every* byte attributable to a rejected row, including its downstream read-ahead. That removes 19.54% of all read bytes:
  - MB/token → 472.6 × (1 − 0.1954) = **380.3 MB/token** (DERIVED).
  - Frame model (FACTS.md:131): wall_cycle = G + B(1−f)/R, G = 32.73 ms, R = 4.84 GB/s, f = 0.301.
  - B′ = 380.3 × 2.055 = 781.6 MB/cycle → wall = 32.73 + 0.7816×0.699/4.84×1000 = **145.6 ms/cycle** → tok/s = 2.055/0.1456 = **14.11 tok/s** (DERIVED). Baseline check: same formula on 971 MB/cycle gives 173.0 ms (vs measured 168.2, within FACTS' ±5% calibration).
  - **Ceiling = +15.8%, i.e. 14.1 of the needed 24.4 tok/s.** This bound already assumes 100% of rejected-row bytes are newly removable and ignores expert-union sharing (FACTS.md:79), which makes the marginal bytes of an extra row *smaller* still.
- Cross-check against the byte requirement: 24.4 tok/s needs ≤174 MB/token at (h=0, R=4.84, f=0.30) (FACTS.md:144), i.e. −63% from 472.6. L15's absolute bound removes 19.5% ⇒ covers at most 19.5/63 ≈ **31% of the required byte cut**, and that under an unrealisable assumption (DERIVED).
- Allowing the best τ in the record (2.38, all-rows, FACTS.md:28) on top of the byte cut gives 2.38/0.1635 = 14.6 tok/s (DERIVED) — and `all` actually doubles the cycle to 237 ms (FACTS.md:28), so this combination is not even physically available.

## 2. Why the premise is backwards (MEASURED, offline)

I parsed `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (4,302,120 B; 3,154 cycles × 1,364 B; 7 positions × 16 candidates of token-id/raw-logit/q, per `index.json:21-30` and `work/w0/w0-F9-a.md:20`). Python struct unpack, no model load. Command (abridged) and full output reproduced in the report body below. Result:

| position | median top-1 q | frac q ≥ 0.999 |
|---|---|---|
| 0 | 1.000 | 0.715 |
| 1 | 1.000 | 0.646 |
| 2 | 1.000 | 0.630 |
| 3 | 1.000 | 0.615 |
| 4 | 1.000 | 0.614 |
| 5 | 1.000 | 0.596 |
| 6 | 1.000 | 0.595 |

**MEASURED**: 60–72% of draft positions are already near-deterministic (q ≥ 0.999) in this saved dataset (@15 GB sampling preset; `draft_reference.bin` + `index.json`). Overall top-1 q median = 1.000, p25 = 0.725 (MEASURED).

Consequence: the near-deterministic positions are precisely the ones with acceptance ≈ 1, i.e. the ones the shipped adaptive budget already commits with the fewest rows (FACTS.md:75-76: row choice maximises E[accepted]/cost(rows)). There is no hidden "cheap verification" to unlock there — the 19.5% wasted reads live on the *low*-confidence rows (FACTS.md:79), and trying to trim those is the confidence-truncation family, which is dead (§3).

Note: q is the *drafter's* proposal probability. Acceptance `u·q < p` (sampling.metal:1665, FACTS.md:77) always needs the target p, which only the full 48-layer forward pass with all expert reads produces. A high q therefore cannot remove any read or any compute by itself; it can only change the row *budget*, which the engine already does.

## 3. Reachable part ≈ 0 — every variant is on the dead list

- **Confidence-truncated verify block** (26-h4): "net near zero: ~−5% tau on truncated cycles offsets ~+2–3% bytes saved" — KILL (`work/w0/w0-F8a-a.md:83`; source `26-haiku-idea-sweep/out/h4-literature.md:49-63`, which itself ends "probably a wash"). This is the direct L15 idea and it is already killed.
- **Drop low-confidence spec reads** (36 lever c): net −0.46 ms/cycle at T=0.05, −12.0 at T=0.10; "confidence does not separate consumed from unconsumed enough" — KILL (`36-late-read-trace/implementation_notes.md:19`; `work/w0/w0-F8b-a.md:31`).
- **Resident-row gate** (33): oracle τ ceiling +0.057 (+2.9%) at zero cost, −1.7% with the needed host split; full row resident in 5/43 cycles at L=0 and 0 at L≥1 — KILL (`33-resident-row-gate/implementation_notes.md:141-151,106-107,137`).
- **Fixed/shorter verify rows, more rows, `all`**: fixed3 −6.3%, `all` 9.02 vs 14.63 tok/s, verify cap already 4 rows — KILL (`work/w0/w0-F8a-a.md:88-90,44`; FACTS.md:28,74-76).
- **Skip unverified rows' reads**: engine already does it (`26-haiku-idea-sweep/out/h1-traces.md:74`, via `moe.metal:167-200`), cited in `work/w0/w0-F8a-a.md:73`.
- **Wavefront early-abort / free-rider branches**: ≤+1–5% or below gate (FACTS.md:117-122; `work/w0/w0-F8a-b.md:35`).
- **Drafter-side changes** (alignment, 8-bit, retraining) are separately killed (`work/w0/w0-F8a-a.md:21,39`; FACTS.md:116-117); spec.md:19 forbids retraining anyway.
- The shipped stack **already** implements the only exact L15 mechanism: adaptive sampled verify with a learned acceptance model choosing rows by E[accepted]/cost (FACTS.md:74-76), cap 4 rows, bonus row only if all accepted. L15's "realisable part" is therefore already in the baseline 12.19 tok/s.

No changed condition exists that would invalidate these kills: the 10.7 GB config has a *smaller* arena (lower hit, FACTS.md:14), which makes confidence-based row trimming less attractive, not more; and the measured near-determinism rate (§2) is high, leaving no unclaimed confident rows.

## 4. Ideas

**0 idea records.** Reason: the single mechanism L15 could propose — trim verify work at near-deterministic positions — is already shipped (adaptive row budget) and its forced variants are independently killed with net ≤0 (26-h4, 36-c, 33, 27-A, 30/32). The absolute byte bound (§1) is +15.8% under an impossible assumption, ~31% of the byte cut 24.4 requires. Sending any L15 record to R4/R5 would consume kill/offline slots on a mechanism already proven net-non-positive.

Falsification test if the coordinator wants the bound checked anyway (offline, no model): on `routes.jsonl` (FACTS.md:101-102) plus `draft_reference.bin` q values, join by cycle and compute, per rejected row, the marginal *new* expert union across 48 layers and the resulting demand+prefetch bytes; verify it is ≤19.5% of 472.6 MB/token and that τ falls by ≥ the 26-h4 amount when those rows are dropped. Sabotage: tag all rows accepted and confirm the script reports 0 removable bytes.

### Offline command used for §2 (MEASURED, output shown above)
```python
import struct
d=open('/Users/zayaantaha/.kaplumba/data/draft-proofreader/draft_reference.bin','rb').read()
# header: <8I = magic,ver,64,1364,112,7,16,3154  (F9-a.md:20; index.json:21-30)
off=64
while off+1364<=len(d):
    rid,apos,cnt=struct.unpack('<QQI',d[off:off+20])
    qs=struct.unpack('<112f',d[off+916:off+916+448])
    for j in range(7): top1=max(qs[j*16:(j+1)*16]); ...
    off+=1364
```
Parsed 3,154/3,154 records. Values are q (drafter proposal probabilities), not target p.
