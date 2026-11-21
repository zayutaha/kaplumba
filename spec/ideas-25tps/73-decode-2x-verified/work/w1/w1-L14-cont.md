# w1-L14-cont — contrarian attack on the L14 frame (width from cache state)

Sources: FACTS.md (2ef948fa) §Speed relation / §What 2x requires / §Frame; `30-verify-rows-sweep/evidence/summary-per-run.txt:1-11`; `30-verify-rows-sweep/implementation_notes.md:14-20`; `33-resident-row-gate/implementation_notes.md:109-154`; `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:127-128`; `work/w0/w0-F8a-a.md:44,46,70,74,83`; `work/w0/w0-F8e-c.md:26`; `~/.kaplumba/bin/splash-chat:37`; sibling reports `w1-L14-{phys,inte,arch}.md`. No model loaded, no files changed.

## Verdict: ZERO ideas. L14 cannot contribute to 24.4 under any width rule — three independent structural kills.

The three sibling reports all converge on "≤1–3% minor, not a 2× lever." I agree with the conclusion but reject their *reasoning frame*: each treats width as a τ lever with a small byte side-effect. The stronger result is that width is **byte-neutral per committed token** and its τ headroom is **structurally capped at +16–23%** while its cycle cost is +112%. It therefore cannot touch either term of the 24.4 requirement. Below is the attack; the dead-list check is folded into each kill.

---

### Kill 1 — the τ ceiling is arithmetic, not empirical (what must be true, and is false)

From BASE counts (FACTS:13–15: 1377 tokens / 670 cycles, accepted 704, drafted 875):

```
τ = 1 + accepted/cycle = 1 + 704/670 = 1.004 + 1.051 = 2.055   (DERIVED, ✔)
```

The leading `1` is the single target-model bonus token per cycle. **Width cannot change it** — it only moves the `accepted/cycle` term. So even a free, perfect width oracle can only grow τ from 1.051 to at most 1.375 accepted/cycle (the all-rows arm, τ 2.375, `30…/summary-per-run.txt:6`), i.e. τ ≤ 2.375 = **+15.6%**.

- At the BASE cycle time (168.2 ms, FACTS:15) that ceiling yields `1000·2.375/168.2 = 14.1 tok/s` — **10.3 tok/s short of 24.4** (DERIVED).
- In reality the cycle does not hold: all-rows gives 237.3 ms and 9.02 tok/s (`summary-per-run.txt:6`; FACTS:28). Widening is **net −38%**, not a gain.
- The cap sweep is flat/negative: cap3/5/6/8 = 14.05/14.31/14.26/14.10 vs prod 14.63, inside the 14.00–14.63 same-config spread (`summary-per-run.txt:1-5`; notes:15-16). The budget ignores the cap entirely (rows/cycle stays 2.18–2.32 in all arms, notes:14) and `fixed_high` is only +1.6% (notes:17).

**FACTS number that makes L14 impossible:** FACTS:28 ("all-rows 7.97 rows/cycle → τ 2.38 but cycle 237 ms → 9.02 tok/s") together with FACTS:33 (24.4 needs ≤185 MB/token) and FACTS:144–147 (τ explicitly *not* on the 2× lever list). No choice of width can convert τ 2.055×168.2 ms into the required 41.0 ms/token.

Dead-list check: this re-kills **`all` rows** (FACTS:119, 9.02 vs 14.63) and **70 D13 cost-min width** (`SIXTY_SHORTLIST.md:127`, 1.55% < 3% gate). Changed condition claimed by siblings = "10.7 GB arena hit 52% vs 15 GB ~87%" — but Kill 1 is *capacity-independent*: τ = 1+accepted and the +0.44 τ all-rows gain is measured at 15 GB where the arena is *more* generous, so 10.7 GB cannot improve on it.

### Kill 2 — width is byte-neutral per committed token (the angle everyone missed)

All three siblings frame "fewer rows when cold" as a τ-vs-bytes trade and assume narrowing cuts MB/token. It does not. Using the measured demand MB/cycle and τ from `30…/summary-per-run.txt:1-9`:

| arm | rows/cyc | τ | MB/cyc | **MB/committed token** (DERIVED) |
|---|---|---|---|---|
| prod | 2.281 | 1.932 | 179.76 | 93.0 |
| cap3 | 2.182 | 1.844 | 171.31 | 92.9 |
| cap5 | 2.255 | 1.883 | 174.59 | 92.7 |
| cap6 | 2.324 | 1.900 | 183.10 | 96.4 |
| cap8 | 2.280 | 1.881 | 187.63 | 99.8 |
| fixed_high | 2.201 | 1.876 | 172.73 | 92.1 |
| **all** | 7.974 | 2.375 | 616.37 | **259.5** |

Across the entire useful width range, B and τ shrink in lockstep: MB/token is invariant at ~92–100 (DERIVED from the cited MEASURED columns). Widening to `all` *doubles* it to 260. Equivalently at 10.7 GB, B/τ = 971/2.055 = 472.6 MB/token (FACTS:14–15) — exact identity.

**Consequence:** the binding 24.4 requirement is ≤185 MB/token (FACTS:33) or ≤174–499 under the frame's h/R/f variants (FACTS:144–145). Width moves that number by ~0% in the narrow direction and *against* it in the wide direction. No cache-state width gate can contribute to the byte ledger; only hit rate (L01/L02), bytes-per-miss (L04/L30/L31) and f/h/R (FACTS:146–147) can. The "cold-cycle throttle saves bytes" claim in `w1-L14-phys.md:28` and `w1-L14-inte.md:23-24` is therefore unproven and, on the only width data on disk, false.

Dead-list check: this *confirms* **26-h4 confidence-truncated verify block** ("net near zero: ~−5% tau offsets ~+2–3% bytes saved", `w0-F8a-a.md:83`) and **27 row truncation** ("K=2 loses tau; production cap 4, 0% further gain", `w0-F8a-a.md:44`) rather than reopening them — the byte side they measured is the same invariance.

### Kill 3 — the whole width evidence base is non-exact (the angle nobody priced)

The shipped chooser is the argmax path: `~/.kaplumba/bin/splash-chat:37` sets `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1`; the exact sequential path is flag-gated off (`w1-L14-arch.md:8`, `VerifyBudget.cpp:99-100`). The argmax is recorded non-exact: p=q chain `P(A)=0.49959` vs target `0.31581` (`w0-F8e-c.md:26`). Every τ/row number above (30 sweep, D13, 26/27/32/33, fixed_high) was measured on that path.

So the sibling reports' "≤3% ceiling" is a bound on the **wrong algorithm** — and spec R1/A4 disqualifies the shipped path outright (`spec.md:15-16,75-76`). The honest statement is: the exact width path is *unmeasured*, so we cannot assert even the ≤3% bound; but Kill 1's τ = 1+accepted ceiling and Kill 2's byte-neutrality are structural and survive the switch. Switching to sequential is an **exactness repair** (already filed by `w1-L14-arch.md` IDEA 1), not a speed lever, and it may lower τ further because its stopping threshold differs from argmax.

### Missed angle — warm→widen is self-defeating (stability, not cost)

`w1-L14-arch.md:43` MEASURED the 8-row union at 43.34 experts/layer vs ~21.92 at 2.97 rows; FACTS:92 puts the arena at a 2064-pair cliff against 2362 slots. A row that is "free this cycle" (warm) is free only because its bytes are already resident — and widening on that signal enlarges the working set that *causes next cycle's evictions*. At this capacity the feedback is strong: "warm → +1 row → bigger union → colder next cycle → −rows" oscillates. This is the same mechanism as **D23** (τ rose, bytes/cycle fell only 5%, +0.39 not +0.76 tok/s, FACTS:26) and **D30** (hit +5 pt, tok/s flat, FACTS:25): extra hits/τ evaporate into arena churn. The inte/arch reports assume warm rows cost 0 SSD bytes and treat the cache as a fixed label; it is a state variable width itself drives. This is a reason to expect the already-small gain to be *smaller*, not larger.

---

## If the coordinator insists on retaining an L14 record

Keep exactly one, and only as a **coupling/exactness term** in R6, never as an independent gain: `w1-L14-arch.md` IDEA 1 (turn on the built `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` exact path + bucket its cost by cache state). Its defensible claim is "makes L01/L10 hit-rate gains convert into τ" (D30 otherwise eats them), bounded by the 33 oracle ceiling **+2.9% at zero cost, −1.7% with the host split** (`33…/implementation_notes.md:130,137,141-154`), i.e. 12.19 → ≤12.54 tok/s. My contrarian verdict on any claimed standalone speed: **KILL** — Kills 1–3 above are capacity- and path-independent.

## Cheapest falsification test of this attack (offline, no model)

Recompute the MB/committed-token column from `30…/summary-per-run.txt` (done above) and sabotage it: replace `τ` with `rows/cyc` in the denominator — MB/token then *varies* with width, which is the error the siblings' gain arithmetic makes. Separately, replay `33-resident-row-gate` with the oracle gate and confirm τ +0.057 ceiling (notes:130); force `warm=1` every cycle and confirm the reported gain exceeds +2.9%, which would falsify Kill 1's τ bound. Both run in seconds on saved text.

**Confidence: high** that L14 cannot reach 24.4 (structural τ bound + byte-neutrality, both from cited measured columns); **med** that its coupled contribution is ≤+3% (D13/33 oracle/D23 live all point there, but the exact sequential path is unmeasured).
