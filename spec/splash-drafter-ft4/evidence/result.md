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

## Attempt 2: engine-selector surrogate (ft4b), KILL
Loss: candidate-selector q (top-16 by logit, bilinear edge from teacher-forced previous target token, T=0.7, top-p 0.8), chained alpha, KL 0.1 on logit-q. Same held-out metric (111 requests, 4,363 samples).

| Step | tau(R=4) | SE |
|---|---|---|
| 0 | 2.676 | 0.040 |
| 250 | 2.635 | 0.042 |
| 500 | 2.670 | 0.041 |
| 750 | 2.662 | 0.040 |
| 1000 | 2.659 | 0.041 |

Early stop at 1000. No gain (best is step 0). Kill.
Evidence: evidence/history_selector.json, evidence/train_selector.log. Trainer: ~/.kaplumba/scratch/draft-ft/ft4/ft4b_train.py, loss ~/.kaplumba/scratch/draft-ft/ft4/acc_loss_sel.py.
