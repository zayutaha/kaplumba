# T7.3h — Existing read-ahead OFF control

Date: 2026-11-02. Model: IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`; binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Method

Compared the existing `SPLASH_EXPERT_READ_AHEAD=off` setting with the bounded-one control at the same 9,200 MiB ARC / isolated-block geometry. All measured requests used the frozen 83-token prompt, greedy seed 42, 128 output tokens, one-token prefix prime, 64 cached prompt tokens, INT8 KV, FP32 state, DFlash/refit-8, auto verification rows, overlap, one prefetch limit, the same binary and no trace or physical-storage sampler. Exact generated response text was reconciled from raw SSE. Request rates below come from native `/status` output-token and decode-wall counters, not SSE chunk timing.

## Results

| Order | Read-ahead | Native decode rate | Decode wall | Memory pressure | Output text SHA-256 |
|---|---|---:|---:|---|---|
| A3, prior control | bounded:1 | 11.0709 tok/s | 11.5619 s | warning | `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` |
| B1 | off | 9.8502 tok/s | 12.9946 s | warning | same |
| A4, bracket | bounded:1 | 10.5909 tok/s | 12.0859 s | warning | same |
| B2, repeat | off | 10.2554 tok/s | 12.4812 s | warning | same |

The two OFF runs have median **10.0528 tok/s** (range 9.8502–10.2554). The four available bounded-one controls (three in T7.3g plus A4) have median **10.9541 tok/s** (range 10.5909–11.0709). OFF is 8.2% below the full bounded-one median; the nearest bracket A3/A4 averages 10.8309 tok/s, 7.2% above the OFF median. This is a directional negative result only: there are two OFF samples, several arms reported warning pressure, and the observed control spread makes a reliable performance claim premature. Retain bounded:1; OFF did not improve the measured workload.

Both OFF runs reported `read_ahead.mode=off`; bounded controls reported `mode=bounded`, `max_speculative_groups=1`. All requests completed 128 tokens with the same visible output text. Native token IDs were not captured for these trace-off arms, so this is not an ID-parity claim. The independent trace-on control in T7.3g reconciles native token IDs with cycle output IDs for the same greedy workload.

## Resource observations and limits

All `/status` samples reported `memory_pressure=warning`. For B2, swap used 2,731.62 MiB before loading, 2,734.88 MiB after the request (+3.26 MiB), and 2,726.88 MiB after shutdown (−4.74 MiB from pre-load). `footprint -p` while Ready reported rounded `phys_footprint=16 GB` and `phys_footprint_peak=16 GB`; it is a coarse rounded sample, not an exact peak acceptance value. System `top` showed 136 MiB unused during the request and 16 GiB after shutdown. ProcessFootprintGuard remained enabled. B1's per-arm swap/footprint start sample was not captured; do not infer its swap delta from B2.

The result rejects only the existing OFF policy as a speed improvement on this short workload. It does not test longer-horizon causal prediction or other read-ahead policies. It does not explain the 50 tok/s gap; the corrected full-cycle result remains around 11 tok/s. Source, binary, prompt, receipts, status snapshots, raw SSE and server logs are adjacent.
