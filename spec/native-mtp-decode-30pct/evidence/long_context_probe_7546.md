# Production-path long-context probe

This is a single smoke measurement, not T0b or acceptance evidence. The input
is [long_context_probe_7546.txt](long_context_probe_7546.txt), 31,324 bytes,
SHA-256 `d7c6b4b13533fce0d700ef420897cef58bfaff0a722cae4f8353cd4c0f9983ba`.
It contains the MTP specification and plan, followed by a question about the
correctness risk and product gate.

Command:

```sh
scripts/gpuq try -- ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-repacked" \
  --prompt-file spec/native-mtp-decode-30pct/evidence/long_context_probe_7546.txt \
  --max-new-tokens 256 --temperature 0 --seed 42 --metrics
```

Observed result: exit 0; `prompt_tokens=7546`; `generated_tokens=162`;
`stopped_on_eos=true`; TTFT 89,873.046 ms; prefill 83.970 tok/s; decode
13.907 tok/s; `peak_resident_pages_bytes=13,478,526,976`. The model reported
12,046,221,312 eligible pages locked during load. It answered with numerical
drift/cached-state divergence as the main correctness risk and G3 as the
pre-integration gate.

GPU status immediately before: no holder, queue 0, 0.2 GiB top-unused, 1721 MiB
swap used. Immediately after: no holder, queue 0, 2.7 GiB top-unused, 1935 MiB
swap used. System swap rose by about 214 MiB. The process was not wrapped with
`/usr/bin/time -l`, so no physical-footprint claim is made. This is one greedy
sample on one specification-derived prompt; EOS ended it before 256 tokens,
the input is 646 tokens short of the 8,192-token cell, and there are no paired
measurements. It cannot satisfy T0b or any acceptance cell.

The executable SHA-256 observed immediately after the run was
`f62f35352a5408598ba807cb384ced1fd9ce94e46dd1420b96e70968b4e7839d`; the
process-launch binary identity and source commit are not independently pinned
for this smoke. Use the frozen executable and fixture manifests for T0b.
