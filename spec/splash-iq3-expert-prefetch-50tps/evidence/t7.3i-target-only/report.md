# T7.3i — IQ3_S target-only versus DFlash diagnostic

Date: 2026-11-02. Splash source `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`; production binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`. Model IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.

## Method

Ran one guarded production server with `SPLASH_DECODE_MODE=target-only-greedy` at 9,200 MiB ARC isolated-block geometry. Other settings matched T7.3g: DFlash prior/refit 8, auto rows, INT8 KV, FP32 state, overlap, staged tile, bounded:1, frozen 83-token prompt, greedy seed 42 and 128 output limit. Enabled the native token and cycle traces. Those traces are diagnostic and add overhead; use `/status` counters and ratio-of-sums only to compare the two trace-on controls, not as untraced acceptance rates. The same binary's DFlash trace-on request from T7.3g is the comparison arm.

## Result

| Arm | Output IDs | Cycles | Accepted draft tokens | Complete cycle wall | Ratio-of-sums rate | Mean cycle |
|---|---:|---:|---:|---:|---:|---:|
| DFlash (T7.3g trace-on) | 128 | 54 | 73 status-credited (98 raw trace selections) | 11,615.934 ms | 11.019 tok/s | 215.110 ms |
| Target-only greedy | 128 | 127 | 0 | 13,556.721 ms | 9.442 tok/s | 106.746 ms |

The exact 128 native token IDs match between DFlash and target-only for this prompt/seed. The target-only path therefore supplies a same-output control for this one case, but it does not close broad T2 exactness or sampled acceptance. `/status` agrees: target-only reports 128 outputs and 13,556.721 ms decode wall (9.4418 tok/s); the DFlash control reports 11.019 tok/s. Both runs reported `memory_pressure=warning`.

DFlash is about 16.7% faster end-to-end than target-only here. It emits 2.370 outputs per complete cycle instead of 1.008, but each DFlash cycle takes about twice as long. DFlash's summed host-step gap is 8,973.500 ms / 11,601.503 ms GPU-command envelope (77.35%); target-only is 9,090.649 ms / 13,531.702 ms (67.20%). Removing those measured gaps leaves request-wall residuals of 2,642.434 ms (48.440 tok/s) for DFlash and 4,466.072 ms (28.659 tok/s) for target-only. These are zero-host-gap counterfactual ceilings, not observed request rates or shader-only timing; the gaps are not automatically physical SSD service.

At the observed DFlash yield of 128/54, 50 tok/s allows 47.407 ms per cycle; measured mean complete-cycle wall is 215.110 ms. The zero-host-gap residual averages 48.933 ms/cycle (48.440 tok/s), 1.526 ms/cycle above the budget, and must be measured rather than assumed achievable. Target-only's ~1.008 output/cycle requires about 20 ms/cycle to reach 50, versus 106.746 ms observed; its zero-gap residual remains about 28.7 tok/s. The mode comparison shows DFlash provides a useful gain on this workload; removing draft execution cannot solve the gap. The main opportunity is reducing host-step gaps while retaining useful multi-token yield, then shaving the small remaining active-work difference.

## Resource and validity limits

Host swap used 2,678.88 MiB before server startup and 2,670.88 MiB after clean shutdown (−8 MiB); `top` reported 14 GiB unused before and 16 GiB after. Runtime status reported warning pressure while loaded. The live process footprint guard stayed enabled. `/usr/bin/time -l` peak footprint was not captured for this run. No physical-device counter was enabled. Do not infer per-process I/O from these traces.

The target-only mode came from the direct server environment `SPLASH_DECODE_MODE=target-only-greedy`; all requests completed successfully. Full bounded traces end with zero drops and `truncated=false`. DFlash comparison traces and status are in `../t7.3g-cache-headroom/`; target-only raw receipts, traces, status snapshots, environment/source identity, swap snapshots and startup log are in this directory.
