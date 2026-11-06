# SPLASH_PACKED_MERGE=spec vs off, sequential sampled A/B (cand13)
Pairs: _BIN cand13/splash-engine, SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1, SPLASH_DRAFT_MATCH_SAMPLER=1, SPLASH_KEEP_LANE=1; spec adds SPLASH_PACKED_MERGE=spec.
Runs: samp_run.sh mab_{1..6}_{off,spec}, order off,spec,off,spec,off,spec, 1024 tokens. Build overlap: run 3 (off) started while a make/clang build was active; all others clean.

| run | arm | tok/s | MB/tok | hit | hash |
|---|---|---|---|---|---|
| 1 | off | 14.56 | 258 | 0.801 | 081fa6b124f8 |
| 2 | spec | 10.63 | 277 | 0.807 | 96c90a5bed10 |
| 3 | off | 14.57 | 256 | 0.804 | 43547ceeb0c2 (build overlap) |
| 4 | spec | 10.97 | 272 | 0.806 | 1948678c4431 |
| 5 | off | 14.69 | 265 | 0.791 | 671fea73aef1 |
| 6 | spec | 10.49 | 286 | 0.794 | e92eba222dce |

off: median 14.57 tok/s, spread 14.56-14.69; MB/tok median 258; hit median 0.801
spec: median 10.63 tok/s, spread 10.49-10.97; MB/tok median 277; hit median 0.806
Hashes differ across every run (expected under the sequential rule: verify width depends on timing); not an equality check.
Verdict: spec-merge is SLOWER than off, about -27% (10.63 vs 14.57), far outside the spread. It also raises MB/tok by about 7%. Not a candidate for shipping in this config.
