# T7.3s: static verify-row cap screen

Date: 2026-11-02. This is a trace-off diagnostic for one 83-token greedy prompt, seed 42, 128 output tokens. Throughput is the engine `/status` per-request output-token delta divided by its decode-wall delta; TTFT is excluded. Server starts were separate for every scored run, and the prompt cache was zero on each scored run.

Pinned build: Splash source `c096d3554518b9a104cc6b664f966c67af7f4c3e`, binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`. Configuration: 9,200 MiB expert cache, INT8 KV, FP32 state, DFlash/refit-8, ARC/isolated, overlap/staged, bounded:1, 8 ahead readers. No trace, GPU profiler, or device counter ran during the scored requests.

| Order | Verify rows | Native decode rate | Decode wall | Tokens | Cached prompt tokens |
|---:|---|---:|---:|---:|---:|
| A1 | auto | 10.322 tok/s | 12,400.383 ms | 128 | 0 |
| B1 | fixed1 | 8.787 tok/s | 14,566.833 ms | 128 | 0 |
| A2 | auto | 11.050 tok/s | 11,583.420 ms | 128 | 0 |
| B2 | fixed2 | 10.507 tok/s | 12,181.776 ms | 128 | 0 |
| A3 | auto | 10.779 tok/s | 11,875.150 ms | 128 | 0 |
| B3 | fixed3 | 10.407 tok/s | 12,299.890 ms | 128 | 0 |
| A4 | auto | 10.495 tok/s | 12,196.610 ms | 128 | 0 |

The four auto anchors have median 10.637 tok/s and range 10.322–11.050. The single fixed1/2/3 samples are respectively 17.4%, 1.2%, and 2.2% below that median. This does not support a static cap speedup; caps 2 and 3 are within the baseline variation. Each scored request generated 128 IDs and ended at the requested length. Concatenated reasoning text SHA-256 was identical for all seven scored captures (`a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`); content channel was empty in all seven. This establishes exact output equality only for this prompt/run configuration.

`/status` advertised the requested policy for each arm; runtime physical target remained 8. Each completed server reported `memory_pressure=warning`, thermal nominal. System swap remained 2,722.81 MiB before and after the scored runs; no material growth was observed. Native `footprint` sampling measured fixed1 at a 16.10 GiB peak and fixed2/auto A2 around 16 GiB. A1, A3, B3, and A4 do not have process-footprint samples, so this screen does not claim per-arm footprint equivalence. All servers were stopped and the engine lock/port released after each run.

## Capture correction / exclusions

The original shared campaign ledger contained old SSE-only receipts, so its identity check correctly refused a native-status append. A2 was first accidentally run without `--native-status`; a second same-server request then reported 64 cached prompt tokens. Both A2 attempts are excluded. The scored A2 above is the fresh-process `auto-a2-fresh` capture with native counters and zero cached tokens. Scored receipts are in this directory; `campaign-corrected.jsonl` contains the native-clock scored sequence.

## Result and next action

Static row caps are not the path to 50 tok/s. The corrected rate is approximately 10.6 tok/s, far from the target. Continue with a mechanism that changes decode-cycle useful work or removes the measured source-demand critical path; do not tune static verify width based on these singleton cap arms. This screen is not R3/R8 acceptance and does not establish behavior on longer prompts, sampled decoding, or other output lengths.

## Supplementary target-only run

After the row-cap sequence, two separate fresh-process trace-off `target-only-greedy` requests used the same prompt and serving configuration. Native `/status` rates were 9.370 and 9.409 tok/s (13,659.922 and 13,603.803 ms for 128 outputs), median 9.390 tok/s; both had zero cached prompt tokens and identical reasoning hashes to DFlash. Against the four-auto median, DFlash was 13.3% faster across these two target-only samples. This confirms that removing DFlash is not a route to 50 tok/s here; the traced T7.3i figures remain a separate timing scope. Both target-only servers reported memory-pressure warning / nominal thermal. The first run's system swap changed from 2,722.81 to 2,787.25 MiB over request and shutdown (+64.44 MiB), not attributable to the model; for the second run, the ending sample was 2,779.25 MiB but no immediately-before sample was saved. Raw/status/log receipts: `target-only*.raw`, `target-only*.json`, `target-only*-status-*.json`, and `target-only*-server.log`.
