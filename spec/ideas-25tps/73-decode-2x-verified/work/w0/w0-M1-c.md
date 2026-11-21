# w0b-M1-c — calibrated decode speed model

Artifacts: `work/w0/w0-M1-c/speed_model.py` (run with `python3 speed_model.py`; writes `calibration.txt`,
`--sabotage` writes `sabotage.txt`), plus `extract.py`/`explore*.py` (scratch fits). No model/engine loaded;
nothing written outside the job directory.

## Model equation

```
wall_ms_per_token = F / tau + (1 - o) * B_per_token * (1 - c) / R
tok_s             = 1000 / wall_ms_per_token
cycle_ms          = F + (1 - o) * B_cycle * (1 - c) / R ,  B_cycle = B_per_token * tau
tok_s             = 1000 * tau / cycle_ms
```

Inputs per config (all read from the cited `result.json` counters):
`tau = metrics.decode_output_tokens / scheduler.decode_batches` (equals `usage.completion_tokens`);
`B_per_token = streamed_experts.decode.read_bytes / tokens`; `c` = page-cache fraction — `0` when
READ_CACHE flags are OFF, else `CACHE_SCALE * max(0, fb - FB0) / fb` with `fb` = steady
`sysm[].file_backed_bytes` (last third median); `R` = SSD rate; `F`, `o`, `CACHE_SCALE` fitted.

## Parameter values

| parameter | value | label | source |
|---|---|---|---|
| F (fixed GPU+host ms/cycle) | 41.739 ms | FITTED | least squares over 14 points |
| o (overlap factor) | 0.050 | FITTED | grid search [0,0.5]; at low bound ⇒ SSD time ~fully exposed |
| CACHE_SCALE | 0.490 | FITTED | grid search; converts Cached-File GB to hit fraction |
| R (SSD rate) | 4.84 GB/s (=MB/ms) | DERIVED | 1/b of flags-off 6-arm sweep fit (`w0-F4-a.md:23`, `w0-F4-c.md:19`) |
| FB0 (flags-off file-backed floor) | 2.34 GB | MEASURED | upper end of flags-off Cached Files 1.82–2.34 GB (`69…/implementation_notes.md:102-121`) |
| implied byte price k=(1-o)/R | 0.1963 ms/MB | DERIVED | arithmetic on fitted/measured above |
| 100%-ceiling alt R | 6.69 GB/s | MEASURED | 72 T05 rand2m (`FACTS.md:86`) |

## Calibration table (actual = assignment MEASURED target, pred = model DERIVED)

| point | tau | MB/tok | fb GB | c | actual tok/s | pred tok/s | err % |
|---|---|---|---|---|---|---|---|
| iso8300 | 2.216 | 248.5 | 1.40 | 0.000 | 15.130 | 14.789 | −2.25 |
| shared9200 | 2.213 | 274.1 | 1.49 | 0.000 | 13.990 | 13.762 | −1.63 |
| shared8100 | 2.306 | 323.4 | 1.82 | 0.000 | 12.600 | 12.258 | −2.71 |
| shared7000 | 2.193 | 365.0 | 2.38 | 0.000 | 10.960 | 11.028 | +0.62 |
| shared6000 | 2.107 | 419.6 | 2.96 | 0.000 | 9.680 | 9.788 | +1.12 |
| shared4950 | 2.176 | 450.8 | 4.67 | 0.000 | 9.590 | 9.287 | −3.16 |
| t9 BASE | 2.055 | 472.6 | 6.23 | 0.306 | 12.190 | 11.808 | −3.13 |
| t9 TOK | 2.289 | 460.5 | 6.08 | 0.301 | 11.910 | 12.288 | +3.17 |
| t4 A (flags off) | 2.081 | 455.0 | 2.01 | 0.000 | 9.140 | 9.144 | +0.05 |
| t4 B (flags on) | 2.176 | 463.2 | 3.80 | 0.188 | 10.855 | 10.755 | −0.92 |
| D23 A | 2.154 | 468.1 | 4.30 | 0.223 | 11.290 | 11.023 | −2.36 |
| D23 B | 2.249 | 426.0 | 4.01 | 0.204 | 11.680 | 11.747 | +0.57 |
| D30 A | 2.122 | 450.1 | 3.74 | 0.000 | 9.095 | 9.257 | +1.78 |
| D30 B | 2.172 | 452.2 | 3.65 | 0.000 | 9.055 | 9.260 | +2.27 |

tau/MB/fb are DERIVED from MEASURED counters; actual tok/s are MEASURED (`FACTS.md:11-17`,
`w0-F4-c.md:5-14`, `72-sixteen-live-tests/tasks.md:17-19,30-33`). **MAX |err| = 3.17%.**

## Leave-one-out table (refit F,o,scale on other 13 points)

| point | actual | pred | LOO err % |
|---|---|---|---|
| iso8300 | 15.130 | 14.766 | −2.40 |
| shared9200 | 13.990 | 13.743 | −1.76 |
| shared8100 | 12.600 | 12.248 | −2.80 |
| shared7000 | 10.960 | 11.035 | +0.68 |
| shared6000 | 9.680 | 9.807 | +1.31 |
| shared4950 | 9.590 | 9.216 | −3.90 |
| t9 BASE | 12.190 | 11.682 | −4.17 |
| t9 TOK | 11.910 | 12.298 | +3.26 |
| t4 A | 9.140 | 9.138 | −0.02 |
| t4 B | 10.855 | 10.740 | −1.06 |
| D23 A | 11.290 | 11.013 | −2.45 |
| D23 B | 11.680 | 11.752 | +0.61 |
| D30 A | 9.095 | 9.298 | +2.23 |
| D30 B | 9.055 | 9.289 | +2.58 |

**MAX LOO |err| = 4.17%.**

## PASS/FAIL

**PASS = True** — every point within ±5% (worst 3.17%) and every LOO within ±8% (worst 4.17%).
Reproduce: `python3 spec/ideas-25tps/73-decode-2x-verified/work/w0/w0-M1-c/speed_model.py` (exit 0).

## Null explanations (required by assignment)

- **D23 (−42 MB/tok → only +0.39 tok/s):** the model keeps A/B at 11.02/11.75 (assigned actual 11.29/11.68).
  τ rose 2.154→2.249 (accepted draft 1.03→1.31/cycle, DERIVED from `metrics.*`), so F/τ fell ~0.8 ms/tok;
  but steady Cached Files FELL 4.30→4.01 GB, so c fell 0.223→0.204 — B's remaining bytes are *less*
  page-cache-served, which cancels much of the byte win. The byte-only fit over-predicted the gain ~2×
  (`w0-F4-c.md:20`); this model predicts +0.73 vs actual +0.39. The transient grow-to-5750M (peak +1.8 GB)
  is why the A/B was killed (`72…/tasks.md:17-19`).
- **D30 level ~9.1 not ~12:** D30 ran on the worktree binary `wt-72-d30/build-d30/splash`
  (`…/out-d30/ab/A_1/result.json:bin`, MEASURED), whose logical read rate is 4.15 GB/s — the flags-OFF
  regime (sweep 3.75–4.25, t4 A 4.19), not the shipped `~/.kaplumba/bin/stack/splash` flags-ON 5.77 GB/s
  (`FACTS.md:16`; `w0-F4-b.md:40-43`). Harness binaries can lack the page-cache flags (`69ni:87-93`).
  Its +5 pp PLE row-cache hit never moved global bytes/token (450.1→452.2), so the model correctly gives a
  flat ~9.1 (DERIVED): c=0, wall 111.7→111.2 ms.

## What-ifs (baseline t9 BASE, tau=2.055, 472.6 MB/tok, c=0.306; all DERIVED model outputs)

| scenario | tok/s |
|---|---|
| BASE check | 11.81 |
| (a) Belady hit 74.2% @2362: reads/tok 196.3→105.5, 254.0 MB/tok | 18.21 |
| (b) unused prefetch removed (−12.4% bytes) | 13.04 |
| (c) SSD at 100% of 6.69 GB/s ceiling | 14.95 |
| (d) tau 3.0, bytes/cycle +30% (971→1263 MB/cyc) | 14.04 |
| (d) tau 3.0, bytes/cycle +60% (971→1554 MB/cyc) | 11.84 |
| (e) bytes/tok for 24.4 tok/s at tau=2.055 | 151.8 MB/tok |

(a) uses `FACTS.md:14,36` (409 routed ×(1−hit)); (b) `FACTS.md:13` (−12.4%); (c) `FACTS.md:86`.
Even oracle replacement alone (18.2) and a perfect SSD (15.0) are short of 24.4 — agrees with `FACTS.md:31-38`.

## Sabotage result

`--sabotage` multiplies F by 1.5 (41.739→62.608 ms/cycle). Max calibration error rises 3.17%→14.20%,
PASS flips True→False. Saved in `sabotage.txt`. This proves the PASS check can fail, not a vacuous pass.

## Caveats (8 lines)

1. F=41.7 ms/cycle is a fitted *effective* constant, not the measured @15 GB GPU ledger (41.03 ms kernels, `FACTS.md:40-47`); no 10.7 GB ledger exists (NOT FOUND).
2. o=0.05 sits at the grid floor; physically SSD time is ~fully exposed (`gpu_ms/wall_ms≈99.8%`, `w0-F4-b.md:11`). Do not treat it as a tunable win lever.
3. c is a proxy: `file_backed_bytes` includes weight-file mappings, so FB0/SCALE are regime-specific; refit when Cached Files change materially.
4. t9 BASE is −3.13% (systematic): the six sweep arms pull F up; a t9-only fit would fit 12.19 exactly but break D30/t4 A.
5. D23/D30 median conventions differ (median of rep medians vs of all turns); assigned actual tok/s used verbatim, model inputs re-derived from JSON.
6. What-ifs hold c and O fixed; ideas that change Cached Files (replacement, arena) must recompute c, not just B.
7. Dead-list checked: this is a calibration model, not an idea — no re-proposals made (`FACTS.md:111-122`).
8. All 14 points are one-run medians; per-run spread ±0.2–1.0 tok/s (`FACTS.md:12`), so ±3% fit is within measurement noise.
