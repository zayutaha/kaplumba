# cand16 validation vs cand12 (shipping)

Binaries: `~/.kaplumba/bin/cand12/splash-engine` (shipped), `~/.kaplumba/bin/cand16/splash-engine` (memtrim + token-embedding streaming, wt-packed edb0407).
Config for all arms: `SPLASH_DRAFT_MATCH_SAMPLER=1 SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 SPLASH_KEEP_LANE=1 SPLASH_IDLE_REPLAY=1`.
Harness: `~/.kaplumba/scratch/bogus0/{samp_run.sh,mt_run.sh}`; driver logs in `~/.kaplumba/scratch/cand16-val/driver.log`.
Nothing shipped.

## 1. Exactness (SPLASH_VERIFY_ROWS=fixed2, sampled preset nothink, seed 42, 512 tokens)

| prompt | cand12 hash | cand16 hash | identical |
|---|---|---|---|
| P1 (harness PROSE) | f84277b6dc12 | f84277b6dc12 | yes |
| P2 (lighthouse story) | 6a76031170e1 | 6a76031170e1 | yes |

Both cand16 runs are valid: the port was free, and each server.log has a `Done` line.

## 2. Single-turn speed (1024 tokens, default verify rows, interleaved, swap recorded before each run)

Valid rerun set (after the coordinator's swap note). Swap was steady at ~2.23-2.30 GB throughout; the run-to-run swap delta was at most 58 MB.

| order | run | tok/s | swap before (MB) |
|---|---|---|---|
| 1 | cand12 | 14.68 | 2294 |
| 2 | cand16 | 14.26 | 2297 |
| 3 | cand12 | 14.61 | 2281 |
| 4 | cand16 | 14.53 | 2281 |
| 5 | cand12 | 14.43 | 2233 |
| 6 | cand16 | 14.46 | 2292 |

| build | median | min | max |
|---|---|---|---|
| cand12 | 14.61 | 14.43 | 14.68 |
| cand16 | 14.46 | 14.26 | 14.53 |

Delta: cand16 is about -1.0% at the median, which is inside the run-to-run spread. No speed gain.

Superseded first set (17:33-17:39, not overlapping the later swap event by timestamps, but rerun per the coordinator): cand12 14.23 / 14.12 / 14.09; cand16 14.69 / 14.36 / 14.43.

## 3. Multi-turn (mt_run, 6 turns, max 400 tokens each)

| build | per-turn tok/s | token-weighted tok/s | TTFT ms (per turn) |
|---|---|---|---|
| cand12 | 14.7, 14.9, 13.6, 12.4, 13.5, 13.8 | 13.86 | 2800, 2800, 2200, 2400, 3400, 2900 |
| cand16 | 14.3, 14.9, 14.2, 13.6, 13.7, 13.6 | 14.09 | 2400, 2600, 2100, 2400, 2500, 2800 |

Caveat: the cand12 multi-turn run was at 16:33 and the cand16 run at 17:39, so the two were not run side by side. Three earlier cand16 multi-turn repeats were labelled contaminated by build overlap and are excluded.

## 4. Memory (engine-reported, `status-after.json`)

| build | memory_actual.peak_bytes | device_peak_allocated_bytes | backend_peak |
|---|---|---|---|
| cand12 | 15,517 MB | 15,517 MB | 15,511 MB |
| cand16 | 14,987 MB | 14,987 MB | 14,981 MB |

Delta: -530 MB, matching the expected ~-500 MB. The same peaks appear on the multi-turn runs. `decode_peak_bytes` and `prefill_peak_bytes` read 0 with `observations_valid: false`, so they were not used. `/usr/bin/time -l` phys_footprint was not captured by the harness, so the footprint figure is not measured here.

## Caveats and findings
- Same binary, same config, same prompt is not bit-reproducible: cand12 speed runs gave six different output hashes across the two sets (88252a55a655, 99dd1feaf13c, 242a68b6d5e4, 3cec6afab83e, 07b8db3cf273, c0f88fe58e31). The exactness claim only holds for the matched fixed2 pair above, so this is a separate issue to investigate.
- Two early cand16 exactness runs were invalid: port 18811 was held by another tester's engine (cand-ra), and the requests went to that server. They are excluded. Hashes were rerun with a port-free guard.
- The mt_run base env also sets `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` on both arms.

## Verdict
- Exactness: PASS (both prompts identical).
- Memory: PASS (-530 MB peak).
- Speed: no gain (-1.0% median, within spread).
- Overall: PASS on correctness and memory. Not a speed win.
