# Implementation notes

- 2026-11-29: Scoped after the Inkling T1e/T1h audits. T1e showed exact matching KV prefix tokens with one lost-state miss; T1h showed class/recency reclaim can remove reusable states but could not identify the specific victim. A branch-aware victim preference is only a candidate, not yet a confirmed fix.
- Verified engine source root: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`; deterministic build id with production Makefile constants is `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, matching the active binary.
- Current developer tools: `xcode-select -p` is `/Library/Developer/CommandLineTools`; `xcrun -find metal` fails. The focused C++ cache test may compile without Metal; verify before considering any broader build.
- No model, service, source code, or running UI was changed for this spec.
