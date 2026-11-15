# notes
- 2026-11-15 session: found work already complete and killed (commits 98e96134, 97637cb1). No GPU used this session.
- Scripts/checkpoints: ~/.kaplumba/scratch/draft-ft/ft4/ (ft4_train.py, ft4b_train.py, acc_loss*.py, run/, run_b/). Original drafter untouched.
- Not done, by choice after kill: online baseline tau/ABAB, zero-training penalty check, sabotage test of loss in ft4b. Unverified: surrogate-vs-metric mismatch (surrogate loss did not track tau).
- Observation: held-out surrogate loss ROSE (0.701 -> 0.745) while training; points to a train/eval q mismatch or a bug rather than "drafter cannot improve". Worth one CPU-only check before any attempt 5.
