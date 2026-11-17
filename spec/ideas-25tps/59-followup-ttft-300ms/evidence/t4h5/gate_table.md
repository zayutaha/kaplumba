# T4h5 gate status

| Gate | Result | Evidence / reason |
|---|---|---|
| 1. Attention matrix, flag on | FAIL | M=4699: 4699 mismatching rows at splits 5/32/64/323; M=387: 387 at all four; M=64: 64 at splits 5/32; M=5 offsets skipped. Unsplit M=4699 repeat has 0 mismatches. Row-0 probes: split 5 differs in 6,136 columns (first 8); split 323 differs in 6,143 (first 1). See final gpujob log and `t4h5_table.md`. |
| 2. Layer-3 d=64 model dump | NOT RUN | Gate 1 failed. |
| 3. Flag-off prompt MD5s | NOT RUN | Gate 1 failed. |
| 4. Flag-on identity, d=64/d=382 | NOT RUN | Gate 1 failed. |
| 5. ABAB x3 timing | NOT RUN | Gate 1 failed. |
| 6. Workspace before/after | NOT RUN | Gate 1 failed; no workspace change was made. |

No sabotage sequence was run because the flagged baseline remained nonzero. Gates 2–6 were not run, as directed.
