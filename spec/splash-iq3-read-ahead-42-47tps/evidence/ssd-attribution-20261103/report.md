# Current-build SSD and GPU attribution, 2026-11-03

One diagnostic native request used the T2a binary (SHA-256 `54aed1d9a8ceede046a4971a79bb1f69b433003c45d467383653416ddeebdaaa`), the T3 baseline profile, the same 127-token prompt, 1,024 output tokens, and `SPLASH_EXPERT_SERVICE_TIMING=1`. No route, slot, or decode JSONL tracing was enabled. Service timing and concurrent device sampling have not been A/B tested for observer cost. The engine's force-load and memory guard were enabled; one model process ran.

Subtracting `status-before.json` from `status-after-1.json`:

| Measure | Request delta |
|---|---:|
| Output tokens / decode wall | 1,024 / 111.815 s (9.158 tok/s) |
| GPU command span | 111.670 s |
| Gaps between GPU work around host steps | 85.216 s |
| Expert host-step work | 81.740 s |
| Demand-reader batch elapsed, summed | 78.748 s |
| Expert demand / prefetch source bytes | 233.910 / 48.949 GB |

`ExpertStore::Impl::stage()` starts each demand batch and synchronously calls `readers->finish(*demand)` within the host step (`runtime/model/ExpertStore.cpp`, T2a checkout). Thus the demand-batch elapsed counter measures time from batch submission to completion, including queueing and read completion, and is nested in expert host work. It is **not** a sum of parallel individual task durations. These values overlap: do not add host gaps, host work, and batch elapsed. They do not separately identify SSD hardware latency versus reader scheduling or other delays inside the batch.

A concurrent `iq3_storage_sample.rb --device disk0 --count 240 --interval-ms 1000` sample showed 271.502 GB of whole-device reads over 107.454 s (2.527 GB/s) in the approximate decode interval 16:44:35–16:46:24 local. The bounds are based on server timestamps and TTFT, rounded to seconds. The counter is system-wide, not process-attributed, and includes background I/O. Disk samples include startup and shutdown outside the selected interval. The request profile used `SPLASH_WEIGHT_NOCACHE=1`.

Swap was 948.56 MiB shortly after process startup, increased during load/warmup, and was 1,108.25 MiB both immediately before and after the request. The process returned normally. Swap and system-wide disk measurements make this a diagnostic measurement, not a clean interleaved throughput benchmark. It does not prove what proportion of read-batch elapsed is physical SSD hardware wait, or predict a speedup from removing reads.

The finding is that the current execution spends most of decode waiting on the expert-read delivery path, not executing model kernels continuously. The high concurrent disk-read rate supports SSD traffic as a major part of that path. This result does not establish a throughput gain or complete T2b's trace-on/off and physical-I/O validation requirements.

To reproduce on the same machine, start the bounded device sampler and run `SPLASH_EXPERT_SERVICE_TIMING=1 ruby screen.rb /tmp/<new-output-dir> 18799` from this evidence directory. `screen.rb` uses an existing local prepared model selection and the pinned `/private/tmp/splash-read-ahead-42-build/splash` build. The sampler command above was run from the Kaplumba root using `spec/splash-iq3-expert-prefetch-50tps/tools/iq3_storage_sample.rb`; no `gpuq` wrapper was used.
