# T7.4c.3 live row-policy smoke

Date: 2026-11-02. Source checkout `/private/tmp/splash-s2-integrated`, branch `experiment/s2-integrated`, commits `87713df` + `d760147`; rebuilt `/private/tmp/splash-s2-integrated/build/splash`. One serialized model server, 9,200M expert cache, INT8 KV, FP32 state, 8,192 context, trace enabled. Trace was disabled for no throughput acceptance; these requests are dispatch checks only.

## Sampled auto

83 input tokens, seed 42, T=1, top-p=.95, top-k=2, 8 output tokens. Native `/status` request delta: 8 tokens / 863.130666 ms = **9.2686 tok/s**, TTFT excluded. The two request cycles each selected exactly the pre-draw maximum: `(budget,max,verified,retained)=(8,8,8,2)` and `(6,6,6,6)`. Trace records also carry temperature bits `1065353216`, top-k 2 and seed 42, confirming these are sampled cycles. The brief 8-token rate includes high variability and is not comparable to the 128-token stage benchmark.

## Greedy auto control

Same prompt, seed, 16 output tokens, T=0. Native `/status` delta: 16 / 1,387.012124 ms = **11.5356 tok/s**, TTFT excluded. Trace row choices include `(budget,max,verified)=(14,8,7)`, so the greedy auto path remains adaptive rather than being forced to its cap.

## Same-process trace and resource capture

A second trace-on auto server process ran the same short sampled (8 token) and greedy (16 token) requests back-to-back. It reproduced the same row results above. The native process footprint sampled with `/usr/bin/footprint --pid 25188 --format bytes` after both requests was `17,151,185,312 B`; system swap was `2,903.56M used` before and after (change 0). The server logged a memory-pressure warning at startup. This is a point-in-time footprint, not a process-lifetime peak. Trace is enabled, so its token rates are not used as throughput evidence.

This confirms the row policy reaches the production Metal graph and the greedy control remains adaptive. It is not a statistical distribution proof or a throughput comparison. The trace and resource checks are complete; the separate performance screen records trace-off native rates.
