# Plan

T1 covers requirements 1–3: reuse the existing Cache::releaseTails selection and window trim. Enable this policy for Inkling in runtime bootstrap. Invoke it from Engine's existing memory maintenance after scratch release and once after the engine drains. Allocation uses an Optional claim and skips maintenance while transfers run. The existing pressure-driven path keeps its prior selection. Add an engine cache fixture for pruned windows and the preserved resume point.

T2 covers requirement 4: compare the candidate to the currently installed binary with one model instance at a time. Report active footprint and early transients separately. A missed Slim allocation limits savings and can be retried by ordinary trim. A bit mismatch or speed regression keeps the candidate out of production.
