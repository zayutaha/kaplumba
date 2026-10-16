# 8k native MTP correctness and acceptance follow-up

Date: 2026-10-16. Diagnostic code commit: `2b25c7d`.

## Finding

The removed assistant prototype allocated 1,024 sliding key-position entries,
but the 8,192-token target cache view exposed `key_count = 8,192`. The online
attention kernel indexes the position buffer through `key_count`; the old
prototype therefore had an out-of-bounds metadata read and could apply invalid
attention masks. The diagnostic now borrows the cache's real `positions` buffer
and passes query position `n-1` directly. This confirms a structural defect in
the recovered prototype. It does not, by itself, prove that this defect caused
every previous output mismatch.

The first diagnostic run also found a reconstruction error in the new encoded
affine GEMV call: it bound the three scalar constants as one packed buffer,
while `affine4_gemv` declares separate constant slots. The result was draft
token `0` on every step. A focused kernel test failed under this mutation with
`left: [0, 0, 0, 0]`, `right: [15872, 15872, 15872, 15872]`. Binding the three
slots separately restored the test. The corrected `affine_gemv` suite passed
2/2 tests. This was a diagnostic reconstruction fault, distinct from the
recovered prototype's position-buffer defect.

## Exactness and acceptance

Using the frozen prose fixture `fixtures/prose-8192.txt`, K=3, greedy decoding,
and 33 requested output tokens:

- `KAPLUMBA_NO_PIPELINE=1`: plain decode and corrected diagnostic MTP returned
  identical 33-token streams over 17 rounds. It issued 47 proposals, accepted
  15, and left the remainder rejected or unverified: **15/47 = 31.91%**.
- This fails the user's confirmed 95% threshold by 63.09 percentage points.
  The first measured required cell is a hard no-go for this assistant/config;
  no K, denominator, or fixture changes were used.
- With default pipelined plain decode, the stream differs at output index 32:
  pipelined plain selected token `600`, while the serial target/MTP route
  selected `532`. A one-row batched-vs-sequential comparison within the MTP
  cache was exact through the run; a sequential replay of the same accepted
  prefix also selected `532`. The default pipeline discrepancy is therefore
  separate from the long-context assistant-position read and remains
  unresolved. No ordinary decode change was made.
- These runs were correctness diagnostics under elevated system swap. Their
  elapsed times are not throughput evidence. No 30% speedup is claimed.

## Commands and validation

The model-loading comparison used the mandatory queue and the isolated
worktree binary:

```bash
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_NO_PIPELINE=1 KAPLUMBA_MTP_TRACE=1 \
  /tmp/kaplumba-mtp-debug-target2/release/examples/native_mtp_compare \
  --prompt-file spec/native-mtp-decode-30pct/evidence/fixtures/prose-8192.txt \
  --max-new-tokens 33 --proposals 3
```

Result: `mtp generated=33 rounds=17 proposed=47 accepted=15
acceptance=0.3191`; final line `token stream exact: true`. The default-pipeline
comparison was the same command without `KAPLUMBA_NO_PIPELINE=1`, using 40
tokens; it first diverged at output index 32 and is recorded in
`/tmp/kaplumba-mtp-8k-corrected.log` and
`/tmp/kaplumba-mtp-8k-row0.log` on the diagnostic host.

Kernel mutation validation and restoration:

```bash
scripts/gpuq try -- /bin/zsh -c 'cd /tmp/kaplumba-mtp-debug && \
  CARGO_TARGET_DIR=/tmp/kaplumba-mtp-debug-target2 cargo test --release \
  -p kaplumba-kernels --test affine_gemv \
  affine4_gemv_encoded_binds_each_scalar_constant_separately \
  -- --exact --nocapture'
```

With the packed-constant mutation, the test failed on the zero output shown
above. After restoring separate constant slots, both affine tests passed.
The engine example built in release mode; its two CPU-only `mtp::tests` passed.

The check `dflash_verify_head::batched_m3_matches_sequential_at_dflash_prompt_token_77`
also passed earlier, but it does not cover the 8k assistant path or default
pipeline discrepancy. T17's full recurrent assistant oracle comparison and
raw cache-state mutation suite remain incomplete. The diagnostic is not
product-integrated.
