# T4h14: valid flag-on rerun

**Summary:** The gpujob `env` workaround is confirmed in-job (`JOB_SPLASH_SPLIT_INVARIANT=1`, and the operator test itself reports `split_invariant_flag=1`). With corrected dim-major V staging, the synthetic PagedAttention matrix has zero mismatches at every valid split under the flag; flag-off has mismatches at splits 5/32/64 for M=4699 and M=387, and split 323 for M=387. Thus the `splits=1` flag fixes this synthetic attention matrix. In the real prefix-415 run, layer-3 attention output matches across all 387 rows with the flag on. Available later-layer dump files are truncated relative to their named row counts, so they do not support a full-row layer-4+ comparison. Flag-off real-model comparison was not run.

## Step 1: fixed-fixture sabotage and restore

The test-only row-major V sabotage was applied at both `store` and `attend` staging sites, with `SPLASH_SPLIT_INVARIANT` unset. PagedAttention failed: M=4699 had 5/32/64 mismatching rows at splits 5/32/64 (split 323 had 0); M=387 had 5/32/64 mismatches at splits 5/32/64 and 64/387 at split 323; M=64 had 0 at splits 5/32. M=5 offsets were skipped. First differing row/column was row 0, column 8 wherever mismatches occurred. The complete output is [row-major sabotage output](sabotage_row_major.tsv).

Both source sites were restored to dim-major V indexing. The corrected flag-off result is [restored fixture output](restore_flag_off.tsv); an extra restored run is [the repeat output](restore_flag_off_repeat.tsv), byte-identical to the first restored output. Its first differences are row 0, column 13 for M=4699 and M=387 splits 5/32/64, and row 323 column 0 for M=387 split 323. M=64 splits 5/32 remain equal. No product source was changed for T4h14.

## Step 2: gate 1 PagedAttention matrix

Counts are mismatching rows; offsets at or beyond M are skipped. Flag-on job output explicitly printed both `JOB_SPLASH_SPLIT_INVARIANT=1` and `split_invariant_flag=1`.

| M | split | Flag off | Flag on |
|---:|---:|---:|---:|
| 4699 | 5 | 5/4699 (row 0, col 13) | 0/4699 |
| 4699 | 32 | 32/4699 (row 0, col 13) | 0/4699 |
| 4699 | 64 | 64/4699 (row 0, col 13) | 0/4699 |
| 4699 | 323 | 0/4699 | 0/4699 |
| 387 | 5 | 5/387 (row 0, col 13) | 0/387 |
| 387 | 32 | 32/387 (row 0, col 13) | 0/387 |
| 387 | 64 | 64/387 (row 0, col 13) | 0/387 |
| 387 | 323 | 64/387 (row 323, col 0) | 0/387 |
| 64 | 5 | 0/64 | 0/64 |
| 64 | 32 | 0/64 | 0/64 |

M=5 has no valid split offsets. Full outputs: [flag off](restore_flag_off.tsv), [flag on](gate_flag_on.tsv). The flag-on result passes the synthetic attention matrix; the flag-off result does not.

## Step 3: real-model layer-3, flag on

Used the real T4g prompt and fresh sequential model jobs: cached prefix 415; one 387-row call versus hidden prefill through prompt token 479 (64 follow-up rows) then the normal request through token 802. Production captures used `SPLASH_PREFILL_DUMP`, not Runtime.cpp cache capture. Each flag-on job printed `JOB_SPLASH_SPLIT_INVARIANT=1`; the two-call hidden request reported 415 cached tokens and a 479-token prompt boundary.

| Layer-3 op | Mismatching rows | First differing row, column |
|---|---:|---|
| Attention norm input | 0/387 | — |
| Indexer query projection | 0/387 | — |
| Indexer key projection | 0/387 | — |
| Prepared indexer query | 0/387 | — |
| Prepared indexer key | 0/387 | — |
| Attention output | 0/387 | — |
| MoE route selection | 0/387 | — |
| MoE route weights | 0/387 | — |
| MoE combine output | 0/387 | — |
| Layer output | 0/387 | — |

QSA score/select are inactive at prefix 415. The complete-row captures above match bytewise. Layer-3 attention therefore matches with the valid flag-on run. The run produced one-call MD5 `082f22fad7840a996ef7e9937759e765` and two-call MD5 `082f22fad7840a996ef7e9937759e765`.

The requested downstream scan was attempted from the production dumps. The layer-4+ hook files do not contain the row counts in their filenames (for example, one-call `layer-4-hidden_state_streams` is 40,960 bytes, while two-call pieces are 40,960 bytes each rather than a complete 387-row tensor). Therefore no defensible all-row first differing layer/op beyond layer 3 can be reported from these captures. No layer-4+ result is claimed. Flag-off real-model comparison was omitted.

## gpujob logs and scratch

- Test build after sabotage and after restore: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968028778-53174-fb59.log`, `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968078710-53493-fb59.log`
- Sabotage run: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968048091-53338-fb59.log`
- Restored flag-off run and byte-identical repeat: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968098567-53653-fb59.log`, `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968600095-65491-fb59.log`
- Flag-on matrix: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968122388-53794-fb59.log`
- Flag-on real one-call and two-call: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968292767-56781-fb59.log`, `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968355039-57289-fb59.log`
- Two earlier real-driver attempts stopped before producing answer/capture results: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968198956-54220-fb59.log`, `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794968225541-54371-fb59.log`.

Raw dumps and the temporary run driver were removed from `/private/tmp/claude-501/t4h14/`; only the evidence tables remain. No staging, commit, or stash operation was performed.
