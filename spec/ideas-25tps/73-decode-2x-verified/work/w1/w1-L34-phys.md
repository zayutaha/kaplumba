# w1-L34-phys — L34 information bound, physicist stance

## Verdict — "is 2x possible within the rules?"

**Not forbidden by information theory, but impossible with zero overlap, and unreachable on current evidence.** The byte floor at 2362 slots is 253.8 MB/token (Belady oracle). At the measured overlap o≈0 this yields 19.0 tok/s — and even at the SSD ceiling (6.69 GB/s) with zero overlap the oracle floor gives only 23.6 tok/s, because 24.4 tok/s at h=0 needs ≤240 MB/token (FACTS:144) which is **below the information floor**. Reaching 24.4 therefore requires overlap h>0 *and* a byte cut beyond any replacement policy. With realisable (non-clairvoyant) bytes ≈450–472 MB/token, even h=1 + 6.69 GB/s tops out at 20–21 tok/s. The only route to 24.4 is three unproven levers at once (overlap, max SSD rate, ≥17% byte cut); the one overlap mechanism ever measured (lookahead prefetch) was flat. Best evidence-backed exact stack: **14–21 tok/s**; 24.4 needs at least one lever that is currently a GUESS.

All tok/s below are `model/frame.py` run this session (read-only, `python3 model/frame.py`), constants G=32.7255 ms, R0=4.84 GB/s, f0=0.301, τ0=2.055, X0=472.6 (FACTS:131-132,14). BASE check 11.88 vs measured 12.19.

## The bound derivation

**1. Byte floor from routing × Belady (DERIVED).** miss = 1−hit; reads/token = ρ·miss with ρ=409/token (FACTS:14); bytes/token x = ρ·miss·s with s=2.405 MB/read (FACTS:70).
- BASE hit 52.0% → x = 409×0.480×2.405 = **472.1 MB/token** (matches FACTS 472.6 ✔).
- Belady@2362 hit 74.2% (FACTS:91, ✔) → 105.5 reads/token → **x_min = 253.8 MB/token** (FACTS:36-38 ✔). This is a hard *information* floor: Belady is offline-optimal replacement for a fixed 2362-slot cache on this access sequence, so no online policy can beat it. It is NOT realisable: horizon-limited Belady = LRU at H≤24, 56.8% at H=48 (FACTS:96-97).

**2. Byte-per-miss floor from quantiser entropy (GUESS — must be measured).** From FACTS:68-69, bits/weight = 8×bytes/1,638,400: IQ2_S 2.562, IQ3_XXS 3.062, IQ3_S 3.438, IQ4_XS 4.250, Q2_0 2.250, IQ4_NL 4.500. GGUF importance quantisers are near-entropy; lossless field-wise recoding can at best reclaim the ~0.1–0.5 bit/weight dead-zone slack → **s_min ≈ 0.85–0.95× current (−5 to −15%, GUESS)**. Lossless ⇒ bit-identical decode, so exactness holds; zstd already failed and field-wise coding is untested (FACTS:115, L04).

**3. Overlap is bounded, not free.** In `frame.py`, wall=(1−h)G+max(hG, io). With io>G this reduces wall by at most h·G ≤ **32.7 ms of the 168 ms cycle (19.5%)**. h is uncalibrated and o≈0 today (FACTS:133-136). So hiding fixed work helps, but cannot substitute for byte cuts.

**4. τ amortisation is weak (DERIVED).** At unchanged x=472.6, h=0, R=4.84, raising τ 2.055→2.4→2.8→4.0 gives 11.88→12.21→12.51→13.08 tok/s (+10%). Bytes scale with committed tokens, so τ only amortises the fixed G; it is not an independent path to 2x. Consistent with spec-30 live: τ 2.38 at 237 ms = 9.02 tok/s (FACTS:28-29).

## The three regimes (DERIVED, `frame.py`)

| config | x needed @24.4 | oracle floor 253.8 clears it? | realisable x≈450 clears it? |
|---|---|---|---|
| h=0, R=4.84, f=0.30 | 174 (FACTS:144) | NO | NO |
| h=0, R=6.69, f=0.30 | 240 | **NO** (254>240) | NO |
| h=1, R=6.69, f=0.30 | 392 (FACTS:144) | YES | NO (450>392) |
| h=1, R=6.69, f=0.45 | 499 | YES | YES (but f bounded by fixed Cached Files 3.7–3.9 GB, FACTS:17) |

**Minimum lever set to reach 24.4 from BASE (τ=2.055, f=0.301):**
- Oracle Belady bytes + max SSD: min h = **0.10** (23.6→24.4). Still needs overlap.
- Unused-prefetch cut (−12.4%, FACTS:142) + max SSD: even h=1 gives only **23.1** — cannot reach 24.4 at any h. So this lever alone is insufficient.
- Unused-prefetch cut + lossless −15% (→x≈352) + max SSD: min h = **0.74**. With measured h≈0 → 19.0 tok/s; at h=1 → 27.2.
- Today's bytes (472.6) + max SSD: even h=1 → **20.3** — cannot reach 24.4 at any h.

Conclusion: every realisable byte stack still needs to hide **≥~0.7 of G**, and the only overlap mechanism tried in this repo (lookahead/reuse-down, 1 layer; FACTS:80) gave no tok/s gain (72 D30: hit +5 pt, tok/s flat, FACTS:25, 72 tasks T07). That is the wall.

---

### IDEA 1 — Measure realisable overlap h from the shipped slot trace (decisive GO/NO-GO gate)
- lens / stance: L34 / physicist.
- mechanism: This is a measurement, not an engine change. The frame model's *only* path to 24.4 requires h≈0.1 (oracle bytes) to 0.74 (lossless bytes); h is explicitly UNCALIBRATED (FACTS:136). Use the already-shipped `SPLASH_EXPERT_SLOT_TRACE` (read_start/finish events, `ExpertStore.cpp:100`, FACTS:148) to measure, per cycle, how many ms of GPU/host fixed work (the 32.7 ms G bucket, FACTS:41-47) overlap in-flight expert reads. Report a distribution, not a point value; compare against h=0 (today's model) and the h needed above.
- exact because: read-only instrumentation, no change to routing, weights, verify or output.
- memory delta: 0 MB (trace is transient; no arena/staging change).
- gain arithmetic: decision value, not tok/s. If measured h≥0.7 → the ≥17% lossless byte cut becomes sufficient and 24.4 is plausible on paper; if h≈0 (expected, since o≈0 today, FACTS:133) → **NO-GO regardless of byte work**, because even oracle bytes top out at 23.6 at h=0.
- dead-list check: not a re-proposal. Prior overlap attempts were *mechanisms* (lookahead prefetch, 72 D30 KILL: hit +5 pt, tok/s flat — FACTS:25, 72 tasks T07); this is the missing *measurement* of the quantity every forecast depends on. FACTS:148 explicitly names the slot trace as the way to measure SSD busy %, unused here for h.
- cheapest offline test: none from my seat (needs a live guarded run — coordinator's job). Offline pre-step: confirm the trace event schema from `ExpertStore.cpp:100` and that saved `wt-stream-sampled-io` traces (FACTS:109, ephemeral) contain the events; if they do, h can be extracted with zero model load.
- confidence: high — `h` is the single largest uncalibrated term and its measurement is decisive and cheap.

### IDEA 2 — Lossless per-field IQ entropy recoding is mandatory but has an entropy ceiling (bound + stackable cut)
- lens / stance: L34 / physicist.
- mechanism: field-wise lossless recoding of IQ grid indices / signs / scales in the expert read→repack→matvec path, decoded bit-exactly with unchanged quant format. This is the ONLY lever that reduces bytes per miss (s) without touching capacity or τ. From the bound: at realistically achievable h≈0.3–0.5 and R≈6.0, x needed is 283–336 MB/token (frame table), i.e. −29% to −40% from 472.6 — **beyond the ~5–15% entropy ceiling** estimated above. So recoding cannot reach 2x alone; it is a stackable ~−10–15% cut that must be paired with overlap and max SSD (then x≈352 needs h≈0.74).
- exact because: lossless transformation of the stored bits; decode reproduces the identical IQ weights, so matvec, routing and the sampling distribution are bit-identical. No quant-format change (spec.md:15-16 preserved).
- memory delta: −bytes on SSD/staging (neutral to arena); 0 MB steady footprint change; no Cached Files growth.
- gain arithmetic: s from 2.405 → ~2.05–2.29 MB (−5–15%, GUESS entropy bound); applied to x=414 (after unused-prefetch cut) → x≈352–393; tps at h=0/R=6.69 = 19.0–21.0, at h=1/R=6.69 = 24.3–27.2 (DERIVED via frame.py). Alone at h=0/R=4.84: 12.9–13.5 tok/s.
- dead-list check: closest kill is generic zstd (FACTS:115: "zstd … dead") and KQuant / lower-bit drafter (SIXTY KILL group, README.md:121). Changed condition: field-wise entropy coding of the structured grid is distinct from generic zstd on opaque bytes, and is lossless (KQuant was lossy/quant-format change). This duplicates L04's lens; I claim only the bound: it must deliver ≥17% to matter at h=1, which the entropy estimate says is unlikely. If L04's offline entropy measurement comes in below 17%, this idea is KILL for the 24.4 target (still useful as a minor stackable).
- cheapest offline test: L04's field-wise entropy estimator on `~/.kaplumba/models/Gxma/Gxma` expert files (stdlib bit counting, no model load) — report achieved bits/weight vs the format bits above; if ≥0.5 bit/weight below format, the ≥17% byte cut is plausible; if <0.2, KILL.
- confidence: low-med — exactness is certain; the size of the lossless gain is a GUESS until the entropy census runs, and the bound says it cannot close 24.4 alone.

### IDEA 3 — Remove the 12.4% unused prefetch (largest known byte waste; stackable only)
- lens / stance: L34 / physicist.
- mechanism: 80.78 GB of reads are prefetched but never consumed (FACTS:13, 12.4% of all reads). Avoid issuing reads whose data will not be used, without cutting useful prefetch — e.g. tighten EARLY_AHEAD / PREFETCH_LIMIT=10 admission using already-available verify-row context, so demand bytes are unchanged. Bound the win first: this is a pure byte cut with no τ or exactness cost *if* identifiable without future knowledge.
- exact because: fewer reads change only which experts are resident and when; routing, weights, verify and sampling are untouched. No output change (same invariant as oracle/predictor, FACTS:73-80).
- memory delta: −0 to −80 GB streamed over a chat (transient); steady footprint 0 MB; staged arena unchanged.
- gain arithmetic: x 472.6→414 (−12.4%); tps at h=0/R=4.84 = 13.2 (FACTS:142), at h=0/R=6.69 = 16.9, at h=1/R=6.69 = 23.1 (DERIVED) — **still short of 24.4 at any h**. Value is as a mandatory stack component, not a standalone path.
- dead-list check: closest kills are prefetch/prediction 05/09/11/14/36/38/39/46 and 72 D30 (FACTS:114) — all *predict more / prefetch more*. This is the opposite: *suppress* provably-unused reads. Changed condition: the 80.78 GB unused-prefetch figure is newly measured at the 10.7 GB config (FACTS:13); no prior kill targeted this waste. Caveat: D30's custom binary lacks READ_CACHE (FACTS:26) and hit +5 pt was flat, so distinguishing "unused" from "useful-but-late" needs the read-level trace from Idea 1.
- cheapest offline test: replay `routes.jsonl` (FACTS:101) through the shipped oracle at 2362 slots and tally prefetch-issued-but-never-demanded bytes per cycle; if a context-only rule identifies ≥50% of the 80.78 GB without dropping any eventual demand read, the byte cut is realisable. No model load.
- confidence: low — identification without future knowledge is the hard part; every earlier attempt to act on prefetch prediction was flat/killed, and the standalone gain is capped at +1.3 tok/s.

## Key sources
- All numbers: `FACTS.md:13-38,41-47,68-70,90-97,114,131-149`; frame model `model/frame.py` (re-run this session, BASE 11.88 vs 12.19).
- Trace structure checked: `routes.jsonl` first `routes` record keys include `inverse` (arena slot / kNoSlot), `verify_rows`, `weight_bits`, `row_contexts` — confirms reuse/union analysis is possible offline.
- Dead list checked: `README.md:8-30`, `SIXTY_SHORTLIST.md:112-133`, `72-sixteen-live-tests/tasks.md:17-40`, `FACTS.md:111-122`. No new hardware, no quality loss, no memory growth assumed anywhere.
