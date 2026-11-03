# Post-prefill cache capacity screen — 2026-11-03

Classification: offline projections only. No IQ3_S model process was run. The
local IQ3_S checkpoint is absent, so neither release bytes nor candidate
footprint have been verified live.

## Capacity arithmetic

`iq3_memory_capacity.rb --assume-prefill-release-bytes 1988165632` projects a
maximum L2 of 2,816 slots at 11,960,631,296 arena bytes. The estimated max
context footprint is 18,790,339,464 B, only 142,456 B below the 18,790,481,920 B
OS cap. The next slot exceeds the cap by 2,020,232 B. The release value is a
scenario input; the runtime now has a release lifecycle, but this amount has
not been observed on a live Qwen IQ3_S run. This is not memory approval.

At L2=3,584, exact arena size is 13,573,210,112 B and the existing released-
prefill footprint projection is 20,402,918,280 B, 1,612,436,360 B over the OS
cap. Thus the 3,584 cache profile that approaches target throughput needs a
separate measured physical saving of at least 1.61 GB.

## Decode replay

The historical one-cycle lookahead replay on the paired 128-output request
produced:

| L1 / L2 | Synthetic predictor | Demand proxy | Rate required at 4.8 GB/s |
|---|---|---:|---:|
| 60 / 2,816 | 80% / 70% | 18.228 GB | 6.18 GB/s for 42 |
| 60 / 2,816 | 90% / 80% | 17.949 GB | 6.08 GB/s for 42 |
| 60 / 2,816 | perfect one-step oracle | 17.638 GB | 5.99 GB/s for 42 |
| 60 / 3,584 | 80% / 70% | 12.944 GB | 4.39 GB/s for 42; ~4.85 GB/s for 47 |

The 2,816-slot profile does not meet the 42 read-byte projection even with a
perfect one-step trace oracle. This is a capacity limit for this replay model;
training a more accurate predictor alone cannot close the gap. The 3,584-slot
80/70 row can clear 42 at the planning assumption but misses 47's 2% overhead
allowance; it also fails the memory projection. Every predictor row is
synthetic and every demand figure is a uniform 2.1 MB/expert proxy, not
physical SSD traffic.

Lowering L1 from 60 to 40 while using L2=3,584 was worse: 19.564 GB proxy with
80/70 prediction, versus 12.944 GB at 60/3,584. The exact per-layout cache
optimizer also searched an 11,960,631,296 B arena cap at L1=40; its best decode
source-demand projection was 24.157 GB, an 8.256 GB / 31.83% reduction versus
its uniform comparison allocation, still above the 42-byte budget. This
optimizer uses exact quantized source bytes per miss, excludes read
amplification, and remains a one-request exploratory replay.

## Commands

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_memory_capacity.rb \
  --assume-prefill-release-bytes 1988165632
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 60 2816 0.8 0.7 42
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 60 2816 0.9 0.8 42
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 60 2816 1.0 1.0 42
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 60 3584 0.8 0.7 42
L1_PROTECT=0 L2_PROTECT=1 ruby \
  spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  1 40 3584 0.8 0.7 42
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_cache_optimizer.rb \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --byte-budget 11960631296 --l1-slots 40 --comparison-l2-slots 2816 \
  --request 1 --phase decode
```

Next decision requires the exact checkpoint: measure released bytes and live
max-context footprint on the rebuilt `4bf5688` binary, then determine whether
the actual predictor can reduce 2,816-profile demand to ≤14.13 GB or whether a
verified 1.61 GB physical saving is available for 3,584.

The [official model card](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
lists IQ3_S as 54.8 GB of transformer weights plus a 28.8 GB n-gram shard
(83.6 GB total). The internal volume has 29 GiB free, so fetching this exact
checkpoint here is not viable; use an existing local or mounted copy.
