# T3b0: one-row speculative greedy probe

## Result

The native token trace contains 32 emitted token IDs for the request. The analyzer compared them with the earlier T3a full-verification control and reported `exact_id_match: true`. The row-1 decode trace contains 31 request cycles and every request cycle reports `verified: 1`; the trace footer reports 42 total cycles including 11 startup warmups. The first batch contained one token, so the analyzer's batch-aware interval was 2163.895 ms and its rate was 14.326 token/s.

This only shows one short prompt had the same greedy token IDs with the two verification settings. DFlash still generated proposals and the target still used its speculative path. It is **not** a target-alone reference, sampled correctness evidence, a 1,000-token run, a 50 token/s result, or an acceptance memory measurement.

## Provenance and conditions

- Target: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, resolved model identity `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- Isolated Splash checkout: `/private/tmp/splash-50tps-control`, HEAD `cc3237738279b883bac2e908c409fdf74702c1d5`, with the copied pre-existing dirty patch and T1–T2c instrumentation. The control and row-1 runs used the same binary (`9e436c54581dab246c6ca7c87178010aad8d054299abd97d0b9a9fa5ce4f62ab`) and metallib (`b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`); only `--verify-rows all` versus `--verify-rows 1` differed between those two requests.
- The binary has the process footprint guard enabled. Run flags: `--port 18765 --max-memory 16G --max-context 8192 --expert-memory 8G --verify-rows 1 --no-webui`; model process launched directly with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `PYTHONPATH=/private/tmp/splash-50tps-control`.
- Request: “Briefly explain why the sky is blue.”, greedy temperature 0, 32 maximum generated tokens. Server reported input 21/output 32, TTFT 1303.487 ms, decode wall 2163.914 ms, and 14.326 token/s.
- Trace settings confirm temperature bits 0 and request cycles confirm `verified: 1`. Startup text incorrectly said `--verify-rows auto`; do not use that startup message to infer the runtime setting.
- System-wide swap used increased from 2075.12 MiB before to 2178.94 MiB after the row-1 process (+103.82 MiB). This violates the zero-growth acceptance condition; it is system-wide and does not establish causal attribution to this process. No row-1 OS physical-footprint peak was captured.
- No other model process was running during this request. The model process exited cleanly before this evidence was analyzed.

## Reproduction and raw artifacts

The exact server and HTTP request launch were run from the isolated control checkout; output files are the raw records in this directory. Re-run token accounting with:

```sh
ruby spec/splash-dflash-50tps-100cache/tools/analyze_native_trace.rb \
  --tokens spec/splash-dflash-50tps-100cache/evidence/t3b-row1/splash-50tps-token-row1.jsonl \
  --compare-tokens spec/splash-dflash-50tps-100cache/evidence/t3a-control/splash-50tps-token-control.jsonl \
  --cycles spec/splash-dflash-50tps-100cache/evidence/t3b-row1/splash-50tps-decode-row1.jsonl
```

The analyzer also lists startup warmups. Filter cycle records to `request == "1"` to inspect only this HTTP request. Raw token, batch, decode traces, server log, and response are preserved beside this README.
