# Inkling Splash prefill profile results

## Method

Used Splash's built-in production-executor `decode-profile` utility, not `KAPLUMBA_GPU_PROFILE` (that environment variable instruments a different Rust engine). The utility loaded the exact served model files, reused the verified installed Metal libraries, and replayed the exact 8,189 and 16,379 prompt token IDs generated from the baseline prompt pattern through Studio `/apply-template`. Settings: BF16 KV, fp32 state, one lane, 8 GiB expert cache, one measured decode cycle. One process ran at a time.

A first attempt with `--answer-tokens 1` failed with `completed request was decoded` because the utility's warmup consumed its sole token before the measured cycle. That failed log is retained; no source changed. The successful runs omit this limit and profile one cycle. That cycle can verify four draft tokens; the prefill attribution is independent of the output count.

The earlier two ordinary served requests, with the wrong profile environment switch, returned 8K 608.4 tok/s and 16K 587.7 tok/s. They are normal cold-prefill measurements, not kernel profiles.

## Commands

The baseline `KAPLUMBA_GPU_PROFILE=1` attempt produced only ordinary request progress because it is a Rust-engine flag; no inference was made from it. The current server was restored before using Splash's profiler.

Build the profiling executable (in `/tmp/inkling-studio-head-cache-t8`, reusing the verified Metal libraries):

```sh
make BUILD=/tmp/inkling-studio-head-cache-t8-build PRODUCTION_AIRS= \
  ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' \
  /tmp/inkling-studio-head-cache-t8-build/engine-tests/decode-profile
```

Each profile run used `/usr/bin/time -l` and this argument shape; substitute `8189`/`prompt-8189.tokens` or `16379`/`prompt-16379.tokens`:

```sh
/tmp/inkling-studio-head-cache-t8-build/engine-tests/decode-profile \
  /tmp/inkling-studio-head-cache-t8-build/splash.metallib \
  /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057 \
  --prompt-tokens 8189 --prompt spec/inkling-prefill-profile/evidence/prompt-8189.tokens \
  --cycles 1 --kv-format bf16 --state-format fp32 --expert-memory 8G \
  --verify-rows auto --widths 1 --attribute on
```

## Results

| Prompt | Normal served baseline | Fused prefill GPU | Attributed dispatch sum | Dispatches | MoE gate/up + down | Q6K prefill | Relative attention |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,189 tokens | 608.4 tok/s | 13,245.54 ms | 13,197.08 ms | 5,336 | 7,337.058 ms (55.6%) | 1,498.390 ms (11.4%) | 1,424.571 ms (10.8%) |
| 16,379 tokens | 587.7 tok/s | 27,525.40 ms | 27,383.43 ms | 10,624 | 14,634.831 ms (53.4%) | 2,995.366 ms (10.9%) | 3,923.237 ms (14.3%) |

The same two M32 MoE pipelines dominate both sizes. At 8K, `moe_expert_gguf_m32_gate_up_s0_softcap4_25` took 4,989.651 ms (37.8%) and `moe_expert_gguf_m32_down_s0` took 2,347.407 ms (17.8%). At 16K they took 9,948.188 ms (36.3%) and 4,686.643 ms (17.1%). The Q6K projection kernel was next at 11.4%/10.9%; attention took 10.8%/14.3% in total.

The expert-store line is for the separate measured B1 decode cycle, not prefill: 2,545/3,072 experts resident in the 8 GiB store, 35 not resident, about 182.7 MiB read per B1 cycle. `moe_expert_load` was under 1% of prefill GPU dispatch time. This points to MoE compute kernels as the prefill opportunity; SSD expert loading is not the dominant measured prefill GPU cost.

Profiler process peak footprints were 15,193,034,232 bytes at 8K and 16,695,020,976 bytes at 16K. They are diagnostic process figures, not matched serving-process memory acceptance values. The original service footprint was 13,223,497,208 bytes before profiling and is recorded after restore in `evidence/footprint-restored.txt`. No kernel or model-quality change was made.

## Build and restoration

- Profile utility build ID: `src-163c9bca4d17094794180281152d73fe59e70c03ab29dcd2319e54713db81ce4` (T8 Splash source plus instrumented benchmark objects).
- Baseline service build ID restored: `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`.
- `splash.metallib` SHA-256: `eb4f453e238e9b62f2d91ca5813406974c04cf716eab1e6c9339da4954483694`.
- `host-step.metallib` SHA-256: `8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a`.
- Restored `/status` is ready and Studio gateway returns HTTP 200; served HTML SHA-256 matches the installed integrated page (`728df005705f2c7976b00a9bd5bb7b940482f494f037d5e11355ec6031eac3a4`).

Raw timings and commands: `evidence/profile-8k.log`, `evidence/profile-16k.log`. Ordinary request records: `evidence/profile-requests.jsonl`. Prompt token files: `evidence/prompt-8189.tokens`, `evidence/prompt-16379.tokens`.
