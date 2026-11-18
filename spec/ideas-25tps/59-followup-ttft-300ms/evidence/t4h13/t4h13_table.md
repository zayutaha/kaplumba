# T4h13 real-model layer-3 comparison

**Summary:** With the real prefix-415 prompt, layer-3 attention output differs on the first 64 follow-up rows in both settings. `SPLASH_SPLIT_INVARIANT=1` does not make attention match. The first differing op is attention output at row 0, column 0 for both flag off and flag on; norm input and indexer query/key stages match. Since flag-on attention does not match, the conditional beyond-layer-3 scan was not run.

## Method and harness note

Used the T4g production path with fresh, sequential server runs: one 387-row call versus a 64-row prefill-only call followed by 323 rows, with the same 415-token cached prefix and prompt. Production captures came from `SPLASH_PREFILL_DUMP` hooks in `runtime/model/Qwen4ExpTarget.cpp`, not the Runtime.cpp cache capture. Each setting used separate one-call and two-call gpujob server jobs. The split run confirmed 415 cached prefix tokens and a 479-token boundary after the first 64 follow-up rows.

A capture-selection issue was found and corrected: the first hidden prefill request contains 479 prompt tokens, while the completed follow-up request contains 802. Selecting only 802 omitted the first piece's per-op output. Final split captures selected both `479,802`; the one-call captures selected 802. The earlier incomplete captures were discarded. The 415-token prefix is below QSA's 512-block activation threshold, so indexer score and select do not execute/capture in this scenario.

## Results

- A (flag unset): first differing op is attention output, row 0 column 0; 64/387 rows differ. See [A per-op table](a_per_op.md).
- B (`SPLASH_SPLIT_INVARIANT=1`): first differing op is attention output, row 0 column 0; 64/387 rows differ. See [B per-op table](b_per_op.md).
- For both settings, attention norm input, indexer query/key projections, and prepared indexer query/key are bitwise equal. Indexer score/select are inactive. Later attention output, residual, route, combine, and layer outputs differ on the affected first 64 rows.
- Greedy answer hashes are the same across settings: one-call `082f22fad7840a996ef7e9937759e765`; two-call `127f80269b260cbfcc5b7fc88807ab0b`. Full table: [answer MD5s](answer_md5s.md).
- No beyond-layer-3 scan was needed because flag-on layer-3 attention output did not match.

## Fixture patch and sabotage

Coordinator fixture-only patch: [fixture_v_packing.patch](fixture_v_packing.patch). The row-major sabotage failed the synthetic attention matrix across its applicable cases (M=4699 all rows at splits 5/32/64/323; M=387 all rows at all four; M=64 all rows at 5/32). This establishes only that the fixture sabotage is detected; the synthetic attention matrix is not used for attention conclusions. Output and the gpujob environment note: [fixture_sabotage.txt](fixture_sabotage.txt).

## Diagnostic change

To support the conditional Step 2 scan if needed, `runtime/model/Qwen4ExpTarget.cpp:94-103` now allows the existing default-off per-row dump helper to include layers 4 onward when `SPLASH_PREFILL_DUMP_MAX_LAYER` is set; default maximum is layer 3. Score-buffer filenames include the layer at `:122-126`, and the call passes the layer at `:541`. The flag-on mismatch meant later layers were not captured or compared.

## gpujob logs

- Test build: `~/.kaplumba/gpujobs/logs/1794966328213-42601-fb59.log`
- Fixture sabotage run: `~/.kaplumba/gpujobs/logs/1794966350706-42765-fb59.log`
- Final production build: `~/.kaplumba/gpujobs/logs/1794967111893-47292-fb59.log`
- A one-call / two-call final captures: `~/.kaplumba/gpujobs/logs/1794967138700-47652-fb59.log`, `~/.kaplumba/gpujobs/logs/1794967410060-49225-fb59.log`
- B one-call / two-call final captures: `~/.kaplumba/gpujobs/logs/1794967254241-48324-fb59.log`, `~/.kaplumba/gpujobs/logs/1794967474469-49572-fb59.log`
- A first expanded-dump job filled available disk before gpujob could write its completion record: `~/.kaplumba/gpujobs/logs/1794966695705-45062-fb59.log`. Those captures were deleted and excluded. Final reruns used the constrained prompt and layer selection above.

Scratch dumps and scripts were under `/private/tmp/claude-501/t4h13/`; raw dumps will be deleted after this evidence is written. No commit, staging, or stash operation was performed.
