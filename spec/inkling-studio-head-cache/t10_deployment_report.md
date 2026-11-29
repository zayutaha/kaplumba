# T10 active T8 deployment

## Deployment

- Active package: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26`.
- Installed the exact T9-accepted executable. Its embedded id is `src-163c9bca4d17094794180281152d73fe59e70c03ab29dcd2319e54713db81ce4`; SHA-256 `a37e947013581bc8ece5a9bc52901912e84a3364ced9fa45db56029569157082`.
- Original executable remains at `engine/splash.pre-t10-src-0fd8c23`, SHA-256 `06c55c7c3b2a615712825e5cc641161b3ad82e66b86217e03c160318b1d08f9b`.
- Restarted only the Inkling backend with its existing settings: 17 GiB max memory, 17,408 context, BF16 KV, auto verify rows, concurrency 1, no disk cache, 8 GiB expert cache. Studio gateway stayed up.
- `/status` reports ready and the expected T8 build id. Studio `:18821` returns HTTP 200.

## Saved Studio follow-up sequence

Replayed the four captured request bodies in order through the existing Studio gateway; all returned HTTP 200 and visible content `READY`.

| Request | Prompt tokens | Cached tokens | Newly prefilled | lost_state |
|---:|---:|---:|---:|---|
| 1 | 2,948 | 0 | 2,948 | false |
| 2 | 2,988 | 2,912 | 76 | false |
| 3 | 3,005 | 2,912 | 93 | true (the deeper 2,944-token state was unavailable) |
| 4 | 3,022 | 2,912 | 110 | false |

Request 3's progress event reports `cache=2,912` and its final usage reports 93 newly prefilled tokens; `lost_state=true` flags a deeper matching state at 2,944 tokens. Request 4 TTFT was 451 ms; reported decode was 54.70 tok/s. Both requests reused the common 2,912-token head. The aggregate status reports one lost deeper-state miss, not a loss of the shared head.

A second sequential replay with a new isolated cache salt confirmed the same boundaries: request 2 reused 2,944 tokens; request 3 reused 2,912 and prefetched 93 tokens despite the deeper-state flag; request 4 reused 2,912 with no lost-state flag. Only the salt differed from the saved bodies. Full captures and per-turn status are in `evidence/t10/probe/`. Host pressure briefly reported `warning` after request 2 and returned to `normal` after request 3; final status is normal.

## Memory evidence

At the final sample, the native engine process footprint was 13,655,461,680 bytes, with a 14,003,523,328-byte peak. Full output is `evidence/t10/footprint-after.txt`. This single post-deploy sample is not a standalone no-growth comparison; the paired T9 A/B remains the direct evidence: T8's exact final footprint was 1,245,160 bytes below baseline and its peak was 14,024,560 bytes below baseline, with the same cache limits and allocation.

## Evidence and commands

- Four request bodies, headers and SSE captures are in `evidence/t10/request{1,2,3,4}.*`; final status is `evidence/t10/status-after.json`. The repeated cache-isolation probe is in `evidence/t10/probe/`.
- The request replay used `curl -N -D <headers> -o <sse> -H 'Content-Type: application/json' --data-binary @<request.json> http://127.0.0.1:18821/v1/chat/completions`, sequentially, with the saved T8 request bodies.
- Verified build identity with `strings engine/splash | rg '^src-[0-9a-f]{64}$'`; verified hashes with `shasum -a 256`; measured the process using `/usr/bin/footprint -f bytes --noCategories <engine-pid>`.
- Rollback: stop the current backend, restore `engine/splash.pre-t10-src-0fd8c23` to `engine/splash`, and relaunch with the same server command/settings. The rollback binary is preserved and unmodified.

## Limits

T10 confirms deployment and shared-head reuse across the saved setting changes. Request 3 missed only the deeper 2,944-token state and correctly resumed at the common 2,912-token boundary. The 100 tok/s decode and 1,000 tok/s prefill targets remain unmet; the M64 performance candidate is still unverified for exactness and has not been installed.
