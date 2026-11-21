# W0b-M1-b — calibrated speed model

Artifacts: `work/w0b/w0b-M1-b/speed_model.py`, `extract.py`, `extracted.json`, `calibration.txt`, `sabotage.txt`.
`extract.py` re-derives every raw number from the cited `result.json` files (read-only). No model/engine loaded.

## Model equation

```
ms/tok = G/tau + (1-o)*(1-f)*x/R          tok/s = 1000/(ms/tok)
f      = k*FB   if the binary honours the shipped READ_CACHE flags, else 0
```

- `G` = fixed GPU+host ms per decode cycle (FITTED).
- `o` = overlap factor, fraction of SSD time hidden behind compute (FITTED, range [0,1]).
- `tau` = committed tokens/cycle = `sum(usage.completion_tokens)/sum(status_delta['scheduler.decode_batches'])` (DERIVED from result.json). BASE tau = **2.055** (DERIVED; FACTS.md:15).
- `x` = logical expert read bytes/token = `sum(status_delta['streamed_experts.decode.read_bytes'])/1e6/completion_tokens` (DERIVED). BASE **472.6 MB/tok** (FACTS.md:14).
- `FB` = median system-wide file-backed bytes (the OS page cache) sampled in `result.json:sysm[].file_backed_bytes` (MEASURED). BASE **6.213 GB**.
- `k` = page-cache fraction scale (FITTED). `f_BASE = k*6.213 = 0.3076`. Physically `k~0.05/GB ~ 1/(hot expert set ~20 GB)`.
- `R` = physical SSD rate = **4.84 GB/s** (DERIVED, not fitted: `1/0.20683` from the flags-OFF 6-arm sweep fit, FACTS.md:20-21).
- `y` (fit target) = `sum(status_delta['model_timing.decode.total_wall_ms'])/completion_tokens` (DERIVED).
- `actual tok/s` = MEASURED tgs medians cited in `work/w0/w0-F4-{a,b,c}.md` (statistics.median of the 4 turns).

## Parameter values

| param | value | label | source |
|---|---|---|---|
| G | **33.1833 ms/cycle** | FITTED | `speed_model.py:fit()` grid search, coarse 0.005 in o / 0.0005 in k |
| o | **0.0000** | FITTED (boundary) | fit hits 0; FACTS.md:11 (gpu_ms/wall_ms=99.8%) corroborates no hiding |
| k | **0.04950 per GB** | FITTED | same fit; `f_BASE=0.3076` |
| R | 4.84 GB/s | DERIVED | FACTS.md:20-21 |
| bytes/read | 2.405 MB | DERIVED | FACTS.md:70 (650.76e9/270591) |

## Calibration table (predicted vs actual tok/s)

Flags for the `on` column: OFF = pre-flag sweep + T4 A + D30; ON = shipped/t9/T4 B/D23.
D30 is **flags-OFF**: its binary is the custom `~/.kaplumba/dev/wt-72-d30/build-d30/splash` (md5 `bac6ebcb…`, vs shipped `9a8f9647…`), launched by `bench/run_d30.py:34,40,114,371`; the launcher `~/.kaplumba/bin/splash-chat:38-39` sets the flags but that worktree's `runtime/model/ExpertStore.cpp` has **no** `SPLASH_EXPERT_READ_CACHE` handler (shipped `wt-59-t4i/.../ExpertStore.cpp:393` does). So D30 sits at the flags-OFF ~4 GB/s byte regime, hence **~9.1 not ~12 tok/s** (same as the pre-flag `shared4950` 9.59 and T4 A 9.14).

| cfg | flags | tau | x MB/tok | FB GB | ms/tok pred | pred tok/s | actual tok/s | err |
|---|---|---|---|---|---|---|---|---|
| iso8300 | OFF | 2.216 | 248.5 | 1.43 | 66.32 | 15.077 | 15.130 MEAS | −0.35% |
| shared9200 | OFF | 2.213 | 274.1 | 1.56 | 71.63 | 13.961 | 13.990 MEAS | −0.21% |
| shared8100 | OFF | 2.306 | 323.4 | 1.86 | 81.21 | 12.314 | 12.600 MEAS | −2.27% |
| shared7000 | OFF | 2.193 | 365.0 | 2.60 | 90.54 | 11.044 | 10.960 MEAS | +0.77% |
| shared6000 | OFF | 2.107 | 419.6 | 3.52 | 102.44 | 9.762 | 9.680 MEAS | +0.85% |
| shared4950 | OFF | 2.176 | 450.8 | 4.68 | 108.40 | 9.225 | 9.590 MEAS | −3.80% |
| t9BASE | ON | 2.055 | 472.6 | 6.21 | 83.76 | 11.939 | 12.190 MEAS | −2.06% |
| t9TOK | ON | 2.289 | 460.5 | 6.24 | 80.25 | 12.461 | 11.910 MEAS | +4.63% |
| t4A | OFF | 2.081 | 455.0 | 2.20 | 109.95 | 9.095 | 9.140 MEAS | −0.49% |
| t4B | ON | 2.176 | 463.2 | 3.77 | 93.12 | 10.739 | 10.855 MEAS | −1.07% |
| D23A | ON | 2.154 | 468.1 | 4.41 | 91.01 | 10.988 | 11.290 MEAS | −2.67% |
| D23B | ON | 2.249 | 426.0 | 4.05 | 85.12 | 11.748 | 11.680 MEAS | +0.58% |
| D30A | OFF | 2.122 | 450.1 | 3.79 | 108.64 | 9.205 | 9.095 MEAS | +1.21% |
| D30B | OFF | 2.172 | 452.2 | 3.77 | 108.72 | 9.198 | 9.055 MEAS | +1.58% |

## Leave-one-out table (refit on 13, predict held-out)

| hold | G | o | k | pred tok/s | actual | err |
|---|---|---|---|---|---|---|
| iso8300 | 33.22 | 0.000 | 0.0495 | 15.074 | 15.130 | −0.37% |
| shared9200 | 33.27 | 0.000 | 0.0495 | 13.953 | 13.990 | −0.26% |
| shared8100 | 33.31 | 0.000 | 0.0495 | 12.305 | 12.600 | −2.34% |
| shared7000 | 33.05 | 0.000 | 0.0495 | 11.052 | 10.960 | +0.84% |
| shared6000 | 33.06 | 0.000 | 0.0495 | 9.767 | 9.680 | +0.90% |
| shared4950 | 33.43 | 0.000 | 0.0495 | 9.215 | 9.590 | −3.91% |
| t9BASE | 33.59 | 0.000 | 0.0495 | 11.911 | 12.190 | −2.29% |
| t9TOK | 33.11 | 0.000 | 0.0505 | 12.559 | 11.910 | +5.45% |
| t4A | 33.34 | 0.000 | 0.0495 | 9.089 | 9.140 | −0.56% |
| t4B | 33.46 | 0.000 | 0.0495 | 10.724 | 10.855 | −1.20% |
| D23A | 33.40 | 0.000 | 0.0495 | 10.976 | 11.290 | −2.78% |
| D23B | 32.86 | 0.000 | 0.0495 | 11.768 | 11.680 | +0.76% |
| D30A | 32.66 | 0.000 | 0.0490 | 9.226 | 9.095 | +1.44% |
| D30B | 32.93 | 0.000 | 0.0495 | 9.208 | 9.055 | +1.69% |

## PASS/FAIL

**PASS.** max per-point |err| = **4.63%** ≤5% (worst t9TOK); max LOO |err| = **5.45%** ≤8% (worst t9TOK). All 14 points and all 14 LOOs are inside the thresholds. `calibration.txt` holds the machine-readable run.

D23 explanation (required): logical −42.1 MB/tok (468.1→426.0) becomes only −25.4 MB/tok physical because `f` also fell (FB 4.41→4.05 GB, so 0.218→0.201). The byte-driven model gain is +0.76 tok/s (10.988→11.748) vs +0.39 measured. The residual ~0.37 tok/s is the measured arena grow/shrink churn in D23 B (3–4 grow-to-5750M/shrink-back per run, peak +1.8 GB; FACTS.md:23, F4-b row 23) — an extra fixed cost the 3-parameter model does not carry, which is precisely why D23 was killed. A bytes-only model predicted +0.76 too (F4-a row 27) and had the same failure.

## What-ifs (page-cache fraction and all un-named inputs held at shipped BASE)

| case | input | predicted tok/s | label |
|---|---|---|---|
| BASE | tau 2.055, x 472.6, f 0.308 | 11.94 | DERIVED |
| (a) Belady hit 74.2% @2362 | 409×0.258 = 105.5 reads/tok → 253.8 MB/tok | **19.06** | reads DERIVED FACTS.md:36; 2.405 MB/read FACTS.md:70 |
| (b) unused prefetch removed (−12.4% bytes) | x 414.0 MB/tok | **13.27** | −12.4% FACTS.md:13 |
| (c) SSD at 100% of 6.69 GB/s ceiling | R 4.84→6.69, f unchanged | **15.37** | ceiling MEASURED FACTS.md:86 |
| (d) tau→3.0, bytes/cycle +30% | x 420.9 MB/tok | **14.03** | bytes/cyc BASE 971.3 MB DERIVED |
| (d) tau→3.0, bytes/cycle +60% | x 518.0 MB/tok | **11.74** | same |
| (e) bytes/tok for 24.4 tok/s @tau 2.055 | x **173.6 MB/tok** (2.72× cut) | 24.4 | target spec.md:6 |

Interpretation: raising tau alone buys little if bytes/cycle grow (14.03 / 11.74 at +30%/+60%); the lever is bytes/token. Even perfect Belady replacement (a) reaches ~19, not 24.4.

## Sabotage result

`python3 speed_model.py --sabotage` multiplies fitted `G` by 1.5 (33.18→49.77 ms/cycle) without refitting `o,k`. Per-point epoch errors 5.09–10.67% (max **10.67%** > 5%), so **PASS → FAIL**. `sabotage.txt` is saved. This shows the calibration genuinely depends on `G`, not on a degenerate fit.

## Caveats (≤8 lines)

1. `f = k*FB` uses system-wide file-backed GB (MEASURED `sysm`), not a direct per-read cache-hit counter (NOT FOUND); `k` is a FITTED proxy, not a first-principles constant — validate before trusting fine what-ifs.
2. For what-ifs, FB (hence f) is held at BASE 6.21 GB; any change that also changes Cached Files must be re-input.
3. o=0 is a boundary fit; an unconstrained fit gives o=−0.019 (within noise) — no measurable SSD/compute overlap at 10.7 GB.
4. tgs medians are single/multi-rep MEASURED values from F4; wall/tok (fit target) and 1000/tgs differ by ≤2%, which is inside the ±5% bar.
5. D30's custom binary ignores READ_CACHE (source grep + md5), so it is correctly modelled flags-OFF; do not classify it by its launcher env.
6. t9 BASE is one rep (FACTS.md:12); its high FB (6.21 GB vs 3.77 for T4 B) is the measured reason it is faster at similar bytes.
7. R=4.84 is a flags-OFF marginal rate; case (c) assumes the 6.69 ceiling is reachable for this read mix (NOT measured at 10.7 GB).
8. GUESS: none used in the fit; the ~20 GB hot-expert-set reading of k is interpretive only.
