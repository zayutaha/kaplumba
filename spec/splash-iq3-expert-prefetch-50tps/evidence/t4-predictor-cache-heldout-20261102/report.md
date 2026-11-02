# Held-out IQ3_S cache trace and trace-off decode repeat

Date: 2026-11-02. This adds one prompt-disjoint trace with complete ExpertStore cache events, then measures the same prompt with tracing disabled. It is an additional diagnostic capture, not a 50 tok/s acceptance run.

## Capture identity

- Splash source: `a26a4184a91ebd3d992ebe801f81039880fc3086`; binary SHA-256 `c76315728f6f2ce8daba62031a7dd1a137d4b9f50c0c5c2a819547dd9719508b`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.
- IQ3_S target, 9,200 MiB expert memory, 32 MiB PLE cache, INT8 KV / FP32 state, DFlash/refit-8, ARC isolated pools, overlap/staged MoE, bounded:1, prefetch limit 1, eight ahead readers, `SPLASH_WEIGHT_NOCACHE=1`, forced load.
- New prompt: 119 input tokens, 32 greedy output tokens, seed 42, zero prompt-cache hits. Its prompt SHA-256 is `0693e975c34d6e736e2244e63b1a9b898fa62b648d9fe7b00e1982d59bf05672`, distinct from the earlier 83-token held-out prompt.
- Capture files use gzip for raw traces. The slot trace ends with 1,603,595 events and `truncated=false`; MoE has 22,176 routes / zero drops; predictor has 517 records / zero drops; decode trace has 11 request cycles plus 2 warmup cycles; token trace contains 32 IDs. Those IDs equal the concatenated 32 IDs in the decode trace.
- `expert_predictor_join.rb` paired all 517 predictions to later target routes, producing 4,136 active rows. All output and feature/route/decode traces completed; the join report is `join-report.json`.

## Held-out cold-byte screen

The existing causal replay joins the 517 predictions to this prompt's complete slot trace. At row-wise top-10, it proposes 21,290 candidate IDs. Of 10.910 GB of known-size actionable cold misses, 6.713 GB match; this is **61.53% known-miss byte recall**. It proposes 12.262 GB of known-size cold candidate reads, giving **54.75% conditional byte precision**. There are 1,502 additional candidate keys without a trustworthy source size. These are replay overlaps, not bytes saved, SSD traffic, or a prediction of throughput.

| Shortlist k | Known-miss byte recall | Conditional byte precision | Known cold candidate bytes | Matched known miss bytes |
|---:|---:|---:|---:|---:|
| 1 | 6.55% | 81.99% | 0.871 GB | 0.715 GB |
| 2 | 14.19% | 81.76% | 1.894 GB | 1.548 GB |
| 4 | 27.75% | 75.45% | 4.012 GB | 3.027 GB |
| 8 | 52.00% | 60.95% | 9.303 GB | 5.671 GB |
| 10 | 61.53% | 54.75% | 12.262 GB | 6.713 GB |

The earlier short trace gave 59.90% recall and 60.27% conditional precision at k=10. This second prompt produces similar recall but lower precision and about 1.9x the proposed cold bytes. It does not support a useful read-admission policy by itself.

## Deadline sensitivity at 50 tok/s

The finite-service replay joins 6,026 source-not-ready demand events to 17,508 unique exact read extents, totaling 12.570 GB across 11 decode cycles. A 32-token request at 50 tok/s has a 640 ms decode window. Under the replay's fixed observed miss set and shared-service model:

| Candidate release assumption | Shared read service | Extents late | Late source bytes | Makespan |
|---|---:|---:|---:|---:|
| Previous cycle | 2.65 GB/s | 17,508 | 12.570 GB | 4.744 s |
| Previous cycle | 15 GB/s | 17,508 | 12.570 GB | 838 ms |
| Previous cycle | 30 GB/s | 335 | 263 MB | 640 ms |
| Decode start (clairvoyant) | 30 GB/s | 180 | 126 MB | 640 ms |
| Decode start (clairvoyant) | 50 GB/s | 105 | 79.8 MB | 640 ms |

The replay shows that even decode-start release needs substantially more than the separately observed ~2.7 GB/s whole-device rate to meet these deadlines. The 12.570 GB are native read extents, not measured physical-device bytes. The replay fixes the observed miss set, assumes future-aware releases, and does not simulate evictions caused by new prefetches; treat it as a diagnostic bound, not a causal online policy or proof of impossibility.

## Replacement-only cache bound

The complete event order also supports an optimistic Belady replacement replay. At the actual 86 slots per pool, observed ARC incurred a 13.261 GB arena-byte miss proxy; full-trace Belady reduces this to 6.848 GB, and free-perfect-warmup Belady to 5.613 GB (57.7% below ARC). This proxy is not native source bytes. The uniform capacity sensitivity is:

| Slots per pool | Expert arena bytes | Free-perfect-warmup Belady proxy | Reduction versus observed ARC proxy |
|---:|---:|---:|---:|
| 86 | 8.670 GB | 5.613 GB | 57.7% |
| 100 | 10.081 GB | 4.037 GB | 69.6% |
| 128 | 12.904 GB | 1.739 GB | 86.9% |
| 160 | 16.130 GB | 0.512 GB | 96.1% |
| 192 | 19.355 GB | 0.065 GB | 99.5% |

Thus even perfect replacement and free warmup at current capacity leave a large proxy miss rate. A 128-slot layout approaches the ~80% source-traffic reduction suggested by separate whole-device measurements, but requires 12.904 GB for the expert arena alone. It has not been loaded or measured live; the process guard, KV/state, draft model and remaining runtime footprint may prevent it. The machine-readable run is `belady-capacity.json`; all percentages compare arena-byte proxies from this trace and must not be read as actual SSD savings or throughput.

## Correctly clocked trace-off decode

After the diagnostic capture, the model was restarted with all trace variables unset and the identical prompt/seed/configuration. Three consecutive same-process 128-output requests produced identical 712-byte reasoning strings (SHA-256 `d2bd92e165fadb8b75da36ef3245e4d343e4e8119868d135be2fddc98f502487`). Native `/status` counters, excluding TTFT, reported:

| Request | Prompt cache | Decode wall | Native tok/s |
|---|---:|---:|---:|
| Warm repeat 1 | 96 tokens | 13.017 s | 9.833 |
| Warm repeat 2 | 96 tokens | 11.620 s | 11.015 |
| Warm repeat 3 | 96 tokens | 11.491 s | 11.139 |

Median is 11.015 tok/s; ratio of summed output tokens to summed decode wall is 10.629 tok/s. The first 32-token cold request in the same server measured 6.735 tok/s; with tracing enabled it measured 6.289 tok/s. These short-request values show cold/warm sensitivity, while the repeated 128-token requests confirm that the current trace-off workload remains around 10–11 tok/s, far from 50.

One system-wide `disk0` counter was sampled outside the request at 00:26:15.683 and 00:26:38.324 UTC. It increased by 36.991 GB during that bracket, which includes 3.43 s before request start and 4.57 s after response completion, along with prefill and any system activity. It is not per-process attribution or a decode-only byte count. System swap was 3,065.81 MiB around the measurement; no per-process peak footprint was captured.

## Reproduction and limits

The trace-on response took 5.088 s native decode for 32 tokens; do not use it as a production rate. Trace-off 128-token requests use the capture receipts in this directory. The byte screen can be rerun with:

```sh
D=spec/splash-iq3-expert-prefetch-50tps/evidence/t4-predictor-cache-heldout-20261102
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_cold_byte_transfer.rb \
  "$D/pairs.jsonl" "$D/slots.jsonl.gz" --top-k 1,2,4,8,10
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_service_deadline_replay.rb \
  --trace "$D/slots.jsonl.gz" --request 1 --tokens 32 --target-tps 50 \
  --release decode_start --readers 32 --rates 15000000000,30000000000,50000000000 \
  --staging-mib 128,512,1024
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_belady_cache_bound.rb \
  --trace "$D/slots.jsonl.gz" --request 1 --phase decode \
  --capacities 86,100,128,160,192
```

Focused checks pass: `iq3_cold_byte_transfer_test.rb` (6 runs / 31 assertions) and `iq3_service_deadline_replay_test.rb` (10 runs / 24 assertions). Replaying both analyses from the compressed slot trace reproduced the archived JSON metrics. No runtime code or prefetch policy changed.
