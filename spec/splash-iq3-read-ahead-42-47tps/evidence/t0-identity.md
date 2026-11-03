# T0 — pinned run identity and receipt audit

Date: 2026-11-03. Raw request and status files are retained under
`t0-existing-screen/` (earlier screen) and `t1-spin-idle/` (the executable
built from the T1 commit).

## T1 executable and loaded model

- Splash source checkout: `/private/tmp/splash-read-ahead-42-47`, commit
  `ed5d3c236218245089b77ee20cb7eaa5991e4872` (`work/read-ahead-42-47`). The
  commit adds the opt-in decode host-step awake/idle diagnostic control.
- Build target: `/private/tmp/splash-read-ahead-42-build/splash`, build
  configuration `6fca97bdce8a209e`; engine build identity
  `src-1c5f1ae02f9ce2d1c2c8403179f661f1a6c7f71637975574bc9e8555e4ac3afd`.
  SHA-256: `ca7fcd7922612893abc525707579785b25e9be26a1f74db414c8b4a3f87d4e77`.
- `splash.metallib` SHA-256:
  `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`;
  `host-step.metallib` SHA-256:
  `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb`.
- Runtime status confirmed the same build ID and loaded layout SHA-256
  `11303e9066bbeade37cf599e28766ef0cb822ae6aa954e4f23dd99ec7ed8b101`.
- Model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`; loaded target
  SHA-256 `ce930ebfbbe5f71b67d227d93a79144f5b5e169b052cc44cf10f215eb024c9db`.
  Target shards are 54,817,524,224 B (`4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`)
  and 28,800,138,432 B (`316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`).
- DFlash draft `Qwen3.8-Flash-Next-DFlash2/model.safetensors`: 1,206,140,008 B,
  SHA-256 `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f`.
  Tokenizer JSON SHA-256 `8e852142d8ab38bb7678f650bd504ba28c29d9c6357e6ed762bebdbd474689eb`;
  tokenizer config `c0398d4e3a44b70c94a4f14c7b5a8d2fa653c6e6d2ed327a0138ba0ef59cd400`;
  chat template `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`.
  These hashes came from the resolved model manifest before its temporary
  `.resolved` directory was removed during server shutdown.
- Hardware from runtime status: Apple M4 Pro, 20 GPU cores, macOS 27.0.0,
  25,769,803,776 B physical memory. Request prompt is the retained 127-token
  field-guide prompt; generation is 128 output tokens, seed 42, temperature 0.
- Launch path: existing Python server wrapper from
  `/private/tmp/splash-t3b1-worktree/.venv/bin/python`, native binary above,
  one engine process, `SPLASH_FORCE_LOAD=1`, DFlash decode, expert execution
  `overlap`, ARC cache, `bounded:1` read-ahead, prefetch limit 1, 8 ahead
  readers, weight nocache enabled, staged MoE, one staging lane, 9,200 MiB
  expert memory, 25,165,824 B PLE memory, 8,192 max context, INT8 KV, FP32
  state, verify rows `auto`. Service timing enabled; spin mode is listed per
  request receipt. No `gpuq` wrapper was used.

## Counter audit and limits

- The older 128-output receipt in `t0-existing-screen/` used runtime build ID
  `src-2350da05b92f7703be523f5a7cecfa4672837570e225e59588519c6efff45289`,
  not the T1 executable. Its earlier record gave the binary SHA-256
  `10f2833ff673fc520885710b1614a6ac49ba87deb173fa40f2eacf8090699336`, but
  did not retain its matching metallib hash. Do not combine it with T1 as an
  exact binary A/B. Recomputed from its before/after status: 128 outputs,
  13,052.87554 ms decode wall, 9.806268324 tok/s, 28,208,431,104 B demand
  source reads, 9,693.000363 ms summed host-step work, and a 4,385-slot,
  9,425,928,192 B arena.
- T1 awake and idle status counters are source-valid; physical-I/O counters
  are explicitly invalid. Per-request deltas are in `t1-spin-idle/README.md`.
  Do not treat the source bytes as physical SSD bytes or sum overlapping reader,
  host-step, and GPU intervals as wall time.
- Engine `memory_actual.peak_bytes` is backend-accounted allocation, not OS
  `phys_footprint`; phase-memory observations were invalid. Therefore neither
  this field nor the model screen proves the 17.5 GiB OS footprint limit.
- The old GPU-span equality cannot be interpreted as useful GPU work. T1's
  awake/idle control compares wall and command span, but there are no correlated
  per-command useful-work timestamps; this remains un-attributed. Service
  timing overhead has not been measured against a timing-disabled paired run.
- The older receipt's before/after status rates were cumulative for requests
  2 and 3; per-request rates must be computed by differencing counters. The
  historical one-lane/four-lane comparison also changed arena capacity and is
  not an isolated lane effect. These confounds remain excluded from causal
  claims.
- Swap snapshots are global system totals. Earlier T1 awake changed reported
  used swap from 1,013.44 MiB to 1,245.31 MiB; idle changed it from 1,224.75
  MiB to 2,000.69 MiB. The idle run overlapped already elevated swap and is
  therefore not a clean A/B. A repeat was stopped when host free memory fell
  to 267 MiB; there is no scored-run claim.
