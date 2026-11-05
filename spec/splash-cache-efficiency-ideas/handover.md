# Handover — five-theory live matrix

Updated: 2026-11-05 10:58:42

One server process per arm; 18 GiB guard on; only one model process.
Harness `/private/tmp/splash-t1/five_theories.py`; raw SSE and logs in
`/private/tmp/splash-t1/` (ephemeral). Results committed here.

Binary SHA-256 `38942cbeefb944463761223e83be75f4fcf1fa7c007320151f3de0d4fa47b28d`;
source `/private/tmp/splash-t8a-coldscore` at `9513de3`.
Model IQ3_S, arena 8,989 MiB / 4,385 slots.

Status: finished

## Arms

| # | arm | theory | tok/s | tok/cycle | accept | hit | MB/token | prefetch GB | unused GB |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ra-off | H1 | 9.2 | 2.3 | 76.7% | 70.0% | 251.3 | 0.00 | 0.00 |
| 2 | ra-b1 | H1 | 9.4 | 2.3 | 74.1% | 69.5% | 231.6 | 5.78 | 1.90 |
| 3 | ra-b2 | H1 | 9.8 | 2.3 | 75.3% | 70.1% | 224.4 | 5.71 | 1.89 |
| 4 | target-prose | H4 | 8.8 | 0.0 | 0.0% | 75.4% | 182.1 | 10.62 | 4.19 |
| 5 | target-repeat | H4 | 18.2 | 0.0 | 0.0% | 96.1% | 31.9 | 17.45 | 15.78 |
| 6 | pred-off | H5 | 9.8 | 2.3 | 75.9% | 70.5% | 221.6 | 5.55 | 1.89 |
| 7 | pred-on | H5 | 9.4 | 2.3 | 76.7% | 70.0% | 236.3 | 5.65 | 3.73 |

## What each arm showed

- ra-off (H1): 9.2 tok/s, 2.3 tok/cycle, hit 70.0%, 251.3 MB/token, prefetch 0.00 GB (0.00 GB unused).
- ra-b1 (H1): 9.4 tok/s, 2.3 tok/cycle, hit 69.5%, 231.6 MB/token, prefetch 5.78 GB (1.90 GB unused).
- ra-b2 (H1): 9.8 tok/s, 2.3 tok/cycle, hit 70.1%, 224.4 MB/token, prefetch 5.71 GB (1.89 GB unused).
- target-prose (H4): 8.8 tok/s, 0.0 tok/cycle, hit 75.4%, 182.1 MB/token, prefetch 10.62 GB (4.19 GB unused).
- target-repeat (H4): 18.2 tok/s, 0.0 tok/cycle, hit 96.1%, 31.9 MB/token, prefetch 17.45 GB (15.78 GB unused).
- pred-off (H5): 9.8 tok/s, 2.3 tok/cycle, hit 70.5%, 221.6 MB/token, prefetch 5.55 GB (1.89 GB unused).
- pred-on (H5): 9.4 tok/s, 2.3 tok/cycle, hit 70.0%, 236.3 MB/token, prefetch 5.65 GB (3.73 GB unused).

## Standing findings carried in

- Prose 9.6–10.0 tok/s at 226.5 MB/token, 70.8% hit; repetition 49.9–56.4 tok/s
  at 30.4–38.1 MB/token. Cycle time tracks demand bytes at ~2.16 GB/s.
- Clairvoyant prose bound 113.1 MB/token = 19.1 tok/s; 42 needs 93.4% hit.

## Next

- All arms complete; write the five-theory verdict and update theories.md.
- Then: scan-protected admission (A3 pollution) and a 1,024-token repetition burn.

## Switching state

- No model process should be running; check `ps aux | grep '[s]plash serve-native'`.
- Reproduce one arm by copying its `env` from `results.jsonl` into the server launch.
- Kaplumba HEAD carries this file and the incremental results.
