# splash-drafter-ft4 result: KILL (no gain)

Held-out: 111 requests, 4,363 scored samples (every 10th decode sample). Metric: tau(R=4), engine selector q, ft3 metric. SE = bootstrap over requests.

| Step | tau(R=4) | SE | surrogate loss |
|---|---|---|---|
| 0 (original drafter, baseline) | 2.676 | 0.040 | 0.701 |
| 250 | 2.665 | 0.041 | 0.745 |
| 500 | 2.667 | 0.041 | 0.753 |
| 750 | 2.675 | 0.041 | 0.733 |
| 1000 | 2.674 | 0.040 | 0.733 |

Gate: keep needs +5% (about 2.81). Result: -0.1% best vs baseline. Early stop at step 1000 (patience 4 evals without a new best). Kill rule (<+3% gain) met.

Online ABAB and greedy identity: not run (only run if kept).
Checkpoints: ~/.kaplumba/scratch/draft-ft/ft4/run/ (adapter_step*.safetensors, adapter_last.safetensors). Original drafter unchanged.
Dataset: heldout_dump 35 conversations / 111 requests; train_dump 53 conversations / 103,722 decode records. train_dump/index.json counters rebuilt from per-record stage labels (backup kept).
Note: the surrogate loss did not track tau; training did not improve the metric. Surrogate uses logit-based q while the metric uses the selector's q (unverified mismatch).
