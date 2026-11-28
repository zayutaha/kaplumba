# Implementation notes

- Started 2026-11-29 after direct profiling on the exact source-matched Splash build. Profile summary and raw logs: `spec/inkling-sampled-profile/evidence/`.
- M32 MoE gate/up + down account for 55.6% of the attributed 8K prefill GPU time. M8 gate/up + down account for 50.3% of the short sampled decode attribution. Lowering expert memory to 7/6 GiB was slower; keep 8 GiB.
- Model target hash `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`; source build ID `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`; BF16 KV/no quantization; serving limit 17 GiB; source checkout commit `d40c250ff248938edebdb91fb6124514e32daeaa`.
- Overall accepted targets remain every sampled 256-token output >=100 tok/s and every cold prompt at 1K/2K/8K/16K >=1,000 tok/s, with no quality or footprint loss. Current baseline does not meet them.
- T1 must check the exact instrumented dispatch names and test entry points. No math change is allowed; if the current source/tests cannot prove bitwise outputs on the changed pipeline, do not proceed.
