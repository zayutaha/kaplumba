# Native Gemma MTP pilot decision — no-go

Date: 2026-10-16. The first required long-context cell was run: prose, 8,192
prompt tokens, greedy, 256 generated tokens, K=3, seed 42. The plain and MTP
arms ran serially in one process with the target loaded once. The MTP arm used
the installed Gemma 4 31B assistant and shared the target's GPU KV buffers.

Observed output:

```text
plain generated=256 eos=false elapsed_ms=117237.848 tok_s=2.184
mtp generated=256 rounds=248 accepted=7 verified=255 elapsed_ms=170069.038 tok_s=1.505
Error: native MTP token stream differs from plain decode
```

The printed tok/s values are request-wide counts divided by elapsed time and
include each arm's separate 8k prefill. They are **not decode-only rates** and
are not used as a performance comparison. The run does establish a hard
correctness failure: the MTP output IDs differ from plain greedy decode. Only
7 proposals were accepted over 248 rounds, far below a plausible basis for
the required 30% gain. That exactness failure at 8k is sufficient to stop the
pilot under R2/G3; no 16k/20k or sampled cells were run.

The first attempt crashed with SIGSEGV in `TextModel::forward_with_hidden`:
long-prefill chunking leaves only the final hidden row in `scratch.last_hidden`,
but the method copied `prompt_len * hidden_size` elements from that row. The
copy now returns the documented final row only. The succeeding full 8k run
loaded all 12,046,221,312 eligible target weight bytes and completed without a
crash, then failed the exact-stream gate above.

Reproduction command (the experimental binary was removed after recording its
SHA-256):

```bash
scripts/gpuq status
scripts/gpuq try -- env CARGO_TARGET_DIR=/tmp/kaplumba-mtp-t1-target \
  /tmp/kaplumba-mtp-t1-target/release/examples/native_mtp_compare \
  --prompt-file spec/native-mtp-decode-30pct/evidence/fixtures/prose-8192.txt \
  --max-new-tokens 256 --proposals 3 --temperature 0 --seed 42
```

Experimental binary SHA-256: `92a950508bbaaa036b8281b1f5313ec552830febd53b4ad38c18fce2c7918881`.

Decision: **do not integrate or enable this MTP path**. The plain production
decode path remains active. The 30% goal is unmet. The diagnostic runner and
unproven round implementation were removed; no claim is made that the native
assistant itself is incompatible or that the exact root cause of accumulated
token divergence was isolated. Reopen only with a narrowly scoped follow-up
that first reproduces and fixes exact target output at the failing 8k cell.

The attempted durable oracle test was later redirected to the original
host-controlled assistant forward after the encoded prototype was removed.
That path failed the wrapped-position hidden fixture at max absolute error
0.96875 (predeclared bound 0.05) and the test source was restored. The encoded
assistant pass had matched both fixtures, but it is not retained as a passing
test in the final tree.
