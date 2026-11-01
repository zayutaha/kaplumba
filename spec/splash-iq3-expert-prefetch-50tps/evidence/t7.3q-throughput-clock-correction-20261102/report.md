# T7.3q — Correct decode throughput clock

Date: 2026-11-02. Hardware IQ3_S production server; single process at a time. Source `/private/tmp/splash-s2-integrated` commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`, binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.

## Correction

The chat capture's first/last nonempty SSE text-event timestamps do not count model token IDs. An SSE text chunk can contain multiple tokenizations' worth of text, so `completion_tokens / first_to_last_generated_output_ns` is only an endpoint approximation, not a valid token throughput clock. TTFT must also stay outside the decode-throughput interval. The exact production rate is the isolated request's native `/status` delta: `decode_output_tokens / decode_wall_ms`. The capture client now has `--native-status`; it brackets one request, rejects active/concurrent requests and invalid/reset counters, and requires the native token delta to equal API completion-token usage. SSE timestamps remain for stream diagnostics only.

## Trace-off 1,000-token-cap runs

Both fresh server processes used the documented 9,200 MiB DFlash/refit-8, ARC/isolated, bounded:1, overlap/staged profile, INT8 KV/FP32 state, 83-token prompt, greedy seed 42, no trace and no device-counter sampling. Both requests stopped naturally at 584 tokens (`finish_reason=stop`), below the 1,000 cap; these are longer diagnostics, not full R8 acceptance runs.

| Run | Native output IDs | Native decode wall | Correct decode rate | TTFT | SSE endpoint estimate |
|---|---:|---:|---:|---:|---:|
| r1, first long capture | 584 | 54,318.318 ms | 10.751 tok/s | 11.478 s | 10.707 tok/s |
| r2, `--native-status` | 584 | 54,969.380 ms | 10.624 tok/s | 11.395 s | 10.576 tok/s |

Native rates have median 10.688 tok/s and range 10.624–10.751 (two runs). Each server reported memory-pressure warning. System swap was 2,631.25 MiB before r1 and 2,636.50 MiB after it (+5.25 MiB); the second run's `/status` snapshots show exactly one completed request, no active request at either boundary, and `0→584` decode IDs. The two SSE approximations happen to be close here; this does not validate them as a general token clock.

At the correct measured 10.688 tok/s median, the gap to 50 tok/s is 4.68×. The correction changes measurement confidence, not speed. No performance code changed in this task.

## Reproduction and files

```sh
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_chat_capture.rb \
  --url http://127.0.0.1:18765/v1/chat/completions \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S' \
  --prompt-file spec/splash-iq3-expert-prefetch-50tps/evidence/prompts/workload-1-short.txt \
  --workload short --mode greedy --replicate nativeclock1000-r2 \
  --raw /tmp/iq3-50tps-native1000.raw \
  --receipt /tmp/iq3-50tps-native1000-receipt.json \
  --campaign /tmp/iq3-50tps-native1000-campaign.jsonl \
  --max-tokens 1000 --temperature 0 --seed 42 \
  --storage-device none --native-status
```

The adjacent JSON receipt embeds both native counter snapshots and their delta; raw SSE is retained for output verification. r1 receipt/raw are included as well. No GPU process remains active.
