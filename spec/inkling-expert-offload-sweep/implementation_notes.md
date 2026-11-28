# Implementation notes

- 2026-11-28: User's standing request is to continue reducing expert-memory use while preserving exact weights/KV and improving sampled decode/prefill on the same Mac; no external hardware or launcher edits.
- Baseline from `spec/inkling-performance-100tps/evidence/baseline-summary.md`: active expert cap 8 GiB, 2,567/3,072 experts resident; process peak footprint 15 GB; sampled decode 54.3–62.6 tok/s; cold prefill 587.5–624 tok/s. Full 100/1,000 targets are not met.
- T1 must distinguish the expert-weight streaming/cache from `--max-cache-disk 0` chat-state cache; do not assume the latter changes weight reads.
- No lower cap has been tested yet. Existing model and Studio remain running at 8 GiB while T1 is read-only.
- T1 Luna confirmed `--expert-memory` is the supported RAM expert-arena control; missing routed experts are read from file-backed stored projections/packed-expert files. There is no explicit CPU-memory vs SSD-streaming selector. `--max-cache-disk` only controls chat/KV state, not expert files. Warm OS file-page-cache reads are an inference, not a selectable Splash mode.
- Luna could not establish a safe restart path because the running process is not launched by `splash-studio`/`splash-chat`. Coordinator read-only inspection confirms current server PID 63275 argv, cwd (installed Splash bundle), binary, model dir, and all launch flags. This task will validate a temporary direct `server.server` restart using those exact arguments with only `--expert-memory` changed; never modify persistent launcher/config, and restore 8G exactly.
# T2 — Safe restart procedure and identities (2026-11-28)

Validated direct, temporary starts from:
`/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26`

Model directory:
`/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057`

The exact restore command was:

```sh
./python/bin/python3 -m server.server \
  /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057 \
  --model local/inkling-2-mini --port 9321 --binary ./engine/splash \
  --max-memory 17G --max-context 17408 --kv-format bf16 \
  --verify-rows auto --max-concurrent-requests 1 --max-cache-disk 0 \
  --expert-memory 8G
```

Only `--expert-memory` changed during candidates. Original process stopped before each new process; engine PID and ready status were checked before sending traffic. Restored service reports model SHA-256 `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`, loaded layout SHA-256 `7c5b89bd0dc9bdab18863b12be93614562ad72a0d8e0a3c43191eaa4622538a3`, build id `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV with no quantization, and expert cap `8,589,784,592` bytes. No persistent launcher or service settings were edited.
