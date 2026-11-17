# T4h3 gate results

| Gate | Result | Numbers / notes |
|---|---|---|
| 1. Attention matrix, flag on | **FAIL / stop condition** | M=4699: 4699/4699 rows mismatch at splits 5, 32, 64, 323; unsplit repeat 0 mismatches. Row 0 first differs at column 8 vs the 2048-row call. M=387: 387/387 at all four splits. M=64: 64/64 at splits 5 and 32; larger offsets skipped. M=5: all offsets skipped. Stage capture shows a differing gathered V input, so no product fix or sabotage/revert run. |
| 2. Layer-3 d=64 dump | NOT RUN | Gate 1 did not pass; stopped at differing attention input. |
| 3. Flag-off md5s, six prompts | NOT RUN | Gate 1 did not pass. |
| 4. Flag-on identity, d=64/d=382 | NOT RUN | Gate 1 did not pass. |
| 5. ABAB x3 timing | NOT RUN | Gate 1 did not pass. |
| 6. Workspace / phys_footprint | NOT RUN | Gate 1 did not pass. Existing T4h2 planner figure is 50,724,864 bytes; T4h3 did not measure allocation or footprint. |

The flagged output and row-0 probe are in `attention-matrix-same-fixture.txt`; the full matrix is also in gpujob log `~/.kaplumba/gpujobs/logs/1794944494987-1143-fb59.log`.
