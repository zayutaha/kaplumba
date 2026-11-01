# T3e.1 — frozen candidate reproduction (2026-11-01)

## Frozen source and build

- Original checkout preserved untouched: `/private/tmp/splash-t24a41-kv`, HEAD `87bd91531f118199931edb3554496152350905f3`; tracked overlay was present before work began. Its status remains those five modified runtime files plus its existing `build` symlink.
- Frozen patch: `/private/tmp/splash-s2-frozen-overlay.patch`, SHA-256 `bdabd915e16f2dea2b4d467595a041b07e0e5e2ebff2f0076599685aef20d4a7`.
- Reproduction: detached worktree `/private/tmp/splash-s2-candidate`, same HEAD; applied patch is `/private/tmp/splash-s2-candidate-overlay.patch`, same SHA-256. The tracked diff is byte-identical to the frozen source patch. No untracked source artifacts remain in candidate worktree.
- Build directory: `/private/tmp/splash-s2-candidate-build`; separate `CARGO_TARGET_DIR=/private/tmp/splash-s2-cargo-target` was set as requested (this Makefile build is C++/Objective-C++/Metal and does not use Cargo).
- Build command: `CARGO_TARGET_DIR=/private/tmp/splash-s2-cargo-target make -C /private/tmp/splash-s2-candidate BUILD=/private/tmp/splash-s2-candidate-build -j8 all` — PASS, exit 0.
- Identity check: same prefix plus `verify-build-identity` — PASS; build id/source hash `src-68ac029c325077054182c4e0f0c1e63601503b4989643a0b8bb3310740e570f5`.
- Binary: `/private/tmp/splash-s2-candidate-build/splash`, arm64 Mach-O, SHA-256 `653b8062f46ca6c69f4444ec961ae6167c4aca971e0185336fa58846c888225b`.
- Metallib: `/private/tmp/splash-s2-candidate-build/splash.metallib`, SHA-256 `1ba9338ddf65fbcf2828d662521d29b55a61d9aec00473b42d1c3ee18a88b8ef`.
- Focused CPU check: built `/private/tmp/splash-s2-candidate-build/engine-tests/weight-source` from the reproduced `WeightSource.cpp`; run passed: `weight source: reads, writes to the open file, replacement and naming PASS`. No GPU tests or model loads were run.

## Changed-file hashes in the candidate

- `runtime/engine/ProcessFootprintGuard.hpp`: `95260de83073ae046765ced472913ff7bc60ab770a2ab76b571b5a51d8666ebc`
- `runtime/model/ExpertStore.cpp`: `60624937fb731f9a6e245e9318dfd22ae5d3ad0088054a39bc5ca878e5fade56`
- `runtime/model/WeightSource.cpp`: `40e04db9d566143ade82b50ccdb4498bf73adc8543b7e405318c017e33f50a60`
- `runtime/ops/MoE.cpp`: `3e7ad731fa99ed2ac8d01ce3a153c2f0cff42af15535ffb0b15044a1b2d5e3ac`
- `runtime/ops/MoE.hpp`: `cd72900dcd855f30c9bc2eb0a0dceb967fd9cb372200ea9774e19484e6fc9f89`

## Candidate changes present in the frozen diff

`ExpertStore.cpp` changes ahead piece size from 512 KiB to 1 MiB, ahead readers default from 4 to 8, adds recent-route history, scores selected prediction candidates with a +100 weight, adds top-16 router-score candidates and boundary-block read-ahead, and changes same-block ahead handling to `finish`. `WeightSource.cpp` adds `SPLASH_WEIGHT_NOCACHE=0`. `MoE.cpp` removes the decode `addPrefetch` graph call. `MoE.hpp` adds `SPLASH_MOE_TILE=staged|register`. `ProcessFootprintGuard.hpp` adds the numeric limit to its fatal message.

## Controls observed in current source/history

Runtime env controls include `SPLASH_EXPERT_ISOLATE_BLOCKS`, `SPLASH_EXPERT_CACHE_POLICY=arc|lru`, `SPLASH_EXPERT_EXECUTION=full|serial|overlap`, `SPLASH_EXPERT_READ_AHEAD=off|baseline|bounded:N`, `SPLASH_EXPERT_PREFETCH_DISABLE`, `SPLASH_EXPERT_PREFETCH_LIMIT` (source default 6, max 16), `SPLASH_AHEAD_READERS` (candidate default 8, max 32), `SPLASH_WEIGHT_NOCACHE`, and `SPLASH_MOE_TILE`. Current code defaults are LRU, shared pools, full execution, baseline read-ahead; `--verify-rows all` pins the all-row verification policy. Historical notes identify 5500M expert memory, 32M PLE, max context 8192, staged tile, WeightSource page-cache mode (`SPLASH_WEIGHT_NOCACHE=0`), 8 readers, and prefetch limit 4–6, but they do not establish one complete, contemporaneous environment manifest for the current overlay.

## Reproducible C0 envelope for the root's review

Pin the control identities explicitly; do not call a default-reset build or silently inherit changed process settings. Use a clean/base control binary and this explicit config, then compare to the frozen candidate as a separate arm. The memory geometry is fixed at `--expert-memory 5500M --ple-memory 32M --max-context 8192 --kv-format int8 --state-format fp32 --verify-rows all`; cache/execution identity is explicitly `SPLASH_EXPERT_CACHE_POLICY=lru`, `SPLASH_EXPERT_ISOLATE_BLOCKS=0`, `SPLASH_EXPERT_EXECUTION=full`, `SPLASH_EXPERT_READ_AHEAD=baseline`. To pin historically used throughput-side settings, explicitly set `SPLASH_MOE_TILE=staged`, `SPLASH_WEIGHT_NOCACHE=0`, `SPLASH_AHEAD_READERS=8`, and `SPLASH_EXPERT_PREFETCH_LIMIT=6`; turn predictor admission off. Record every other inherited `SPLASH_*` variable as unset/its actual value.

Use the exact user-sampler payload at `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.1-cache-repeat-20261101/sampled-first-request.json`: prompt text is the microkernel/monolithic-kernel explanation, `max_tokens=128`, `seed=42`, `temperature=1.0`, `top_p=0.95`, `top_k=2`. Reuse the exact request bytes and cache-salt condition across arms. The prior two-salt repeat deliberately forced prefill; do not interpret it as hot decode. Any performance run must record prefill/cache effects, output-token count, cycle counts, store counters and complete server/binary/metallib identities.

This is an explicit baseline envelope recommendation, not a claim that all these settings were present in a prior run. Since several candidate behaviors are hardcoded in the dirty source, a valid C0 requires a separately built clean/base source arm with the *same* explicit runtime geometry and sampler; candidate env toggles alone cannot remove all overlay behavior. No model run was performed here.
