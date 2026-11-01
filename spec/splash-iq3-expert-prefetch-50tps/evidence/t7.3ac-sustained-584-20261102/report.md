# T7.3ac — sustained native greedy generation

Date: 2026-11-02 local. One isolated native server request ran on the current best DFlash profile. Primary throughput is the native per-request emitted-token delta divided by decode wall time; TTFT is excluded. The request was allowed to stop naturally.

## Configuration

- Splash source `d760147da3b13ded672b3a1bf82b166e837b51a0`; binary `/private/tmp/splash-s2-integrated-build/splash`, SHA-256 `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- IQ3_S Qwen3.8 Flash Next; 9,200 MiB expert memory; INT8 KV / FP32 state; DFlash/refit 8; `SPLASH_WEIGHT_NOCACHE=1`; ARC/block-isolated overlap/staged; bounded:1 and prefetch limit 1; 8 ahead readers; context 8192.
- Same frozen 83-token prompt, greedy temperature 0, seed 42. Requested up to 1,024 output tokens; natural EOS stopped at 584. No profiler, trace, or storage counter.

## Result

- Native `/status` delta: 584 output token IDs / 51,639.614 ms decode wall = **11.309 tok/s**; TTFT excluded.
- TTFT: 10.770 s. First-to-last nonempty SSE text-event span: 51.853 s, or 11.265 tok/s as a secondary check. Native status reported one completed request, 584 tokens, and zero active requests at the end.
- Process log rounded this to 11.2 tok/s. Raw response: `/tmp/sustained-1024.raw.json`; receipt: `/tmp/sustained-1024.receipt.json`.
- System swap was 2,927.19 MB after teardown, unchanged from before the run. No per-process footprint or physical-device counter was collected.

## Interpretation

The longer natural-EOS request confirms the short-request native rate is representative for this prompt/configuration: it sustained about 11.3 tok/s over 584 emitted tokens. The user-provided receipt clock gives 11.27 tok/s on the same request, close to native status. This removes the short 128-token cap as an explanation for the ~4.4x gap to 50 tok/s. It remains one workload and one replicate, not R8 acceptance or a general performance claim.
