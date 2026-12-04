# Plan

T1 covers requirements 1–3: reuse the existing Cache::releaseTails selection and window trim. Enable this policy for Inkling in runtime bootstrap. Invoke it from Engine's existing memory maintenance after scratch release and once after the engine drains. Allocation uses an Optional claim and skips maintenance while transfers run. The existing pressure-driven path keeps its prior selection. Add an engine cache fixture for pruned windows and the preserved resume point.

T2 covers requirement 4: compare the candidate to the currently installed binary with one model instance at a time. Report active footprint and early transients separately. A missed Slim allocation limits savings and can be retried by ordinary trim. A bit mismatch or speed regression keeps the candidate out of production.

T3 isolates the existing lossless disk-window prototype from the extent geometry experiment. Use the same prototype binary with only disk-backed windows switched, verify every native token on main/follow-up/branch requests, and warm multiple older branches before the main prompt. Use the matching version of the Python server. Restore the Studio manager after the run. This screen precedes any port or deployment.

T4 starts from Studio's deployed scratch/empty-extent fix, excluding the failed T1 pruning candidate. Port the existing disk-window patch and its restore fixtures without changing extent geometry, shader libraries or the default. T5 repeats the same-binary comparison in both modes on the current protocol. A longer old-branch TTFT might be repeatable because a stored Full page must be read before it is usable. Keep the port opt-in unless timing data clear the gate.
