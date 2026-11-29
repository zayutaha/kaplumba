# Early-prefetch live A/B capture

Protocol: four fresh-server arms in A1/B1/A2/B2 order, one 128-token request per arm, identical prompt and seed (42), same native binary, same model identities, 6G expert memory, LRU, baseline read-ahead, predictor admission off, prefetch limit 1. A sets `SPLASH_EXPERT_EARLY_PREFETCH=0`; B sets it to `1`. Trace env vars are unset for timing. The Ruby footprint sampler records OS `phys_footprint` at 0.5 s intervals; rates are diagnostic under that sampler overhead. Each arm must stop fully before the next starts.

Binary: `/private/tmp/splash-early-prefetch-one-expert/build/splash`, SHA256 `4c615036031fb95edb0b0185fd7cb6734de0c1de1b9f2cde959a63af0cba29af`; worktree HEAD `2863ab6` (reviewed early-prefetch implementation and safety follow-up). The mandatory live process guard is enabled by `SPLASH_FORCE_LOAD=1`; server config is passed as `--expert-memory 6G`. Target SHA256 expected by status is `255404e4cbc9c6fb1b1f37ff13595253a7dc437f6da190e96ae7001eb06e452e`.

Run `./run-arm.sh A1`, then B1, A2, B2. The script refuses to overwrite prior arm evidence, checks readiness, target identity, LRU and baseline read-ahead, hashes all responses/status files, and stops the server between arms. No benchmark has run yet at the time this protocol was written.

## Results

All four fresh-server arms completed the same fixed-seed request: 77 input tokens, 128 output tokens, 1 completed and 0 failed. Every response has SHA256 `a84c4220d4192a153a25fb4aae351213aa9036c7c27ec2c9e0aba0ec5d2f406a`; each drafted 141 tokens and accepted 56 (39.72%). Memory pressure stayed normal and thermal state nominal. The live status reported an 18,432 MiB (`19,327,352,832` byte) process guard budget for each arm. No slot/MoE/decode trace env was enabled.

| Arm | Early prefetch | Startup staging bytes | Max OS phys_footprint | TTFT ms | Request wall ms | Stream tokens/s | Prefetch bytes / useful / unused |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | off | 880,803,840 | 16,890,974,528 | 10,452.4 | 34,712.3 | 5.235 | 7,249,739,776 / 5,117,345,792 / 2,132,393,984 |
| B1 | on | 883,556,352 | 16,892,924,368 | 10,279.2 | 35,532.8 | 5.029 | 7,228,948,480 / 4,985,389,056 / 2,243,559,424 |
| A2 | off | 880,803,840 | 16,871,461,184 | 10,217.1 | 34,583.0 | 5.212 | 7,249,739,776 / 5,117,345,792 / 2,132,393,984 |
| B2 | on | 883,556,352 | 16,893,137,312 | 10,226.5 | 35,547.0 | 5.016 | 7,229,440,000 / 5,004,541,952 / 2,224,898,048 |

Median A/B: TTFT 10,334.7 / 10,252.8 ms; wall 34,647.7 / 35,539.9 ms; stream rate 5.224 / 5.022 tokens/s. Maximum footprint was 16,890,974,528 / 16,893,137,312 bytes across all arms, below the 18 GiB guard. The B configuration adds exactly 2,752,512 bytes of staging; arena stays 5,556,338,688 bytes. Output and draft acceptance were identical. In this bounded single-prompt run, early prefetch did not improve measured throughput and B was about 0.89 s slower by median wall time; treat the timing as directional only because there are two repetitions and the footprint sampler polls every 0.5 s. Evidence does confirm the setting is active and remains within the guard.

All arms stopped cleanly before the next started. No native server remains listening on port 8776. Per-arm `status-before.json`, `status-after.json`, response, footprint samples, host memory/swap snapshots, server log, summary, and SHA256SUMS are retained in their respective directories. `summary.json` records measured response timing and output plus final route/read counters. The binary SHA256 is identical in each arm manifest.
