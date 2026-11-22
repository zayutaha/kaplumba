# 75 Implementation Notes — Handover Log

## 2026-11-22: Integration Initialization
- User confirmed implementation of the two validated winners from Spec 72 (P10 and P29) under the strict 10.7 GB memory limit.
- Baseline: `~/.kaplumba/bin/splash-chat` uses `--expert-memory 4950M` (2362 slots, 4738 MiB arena).
- P29 implementation source: tested in `~/.kaplumba/dev/wt-72-p29/runtime/ops/LinearGguf.cpp`.
- P10 implementation source: tested in `~/.kaplumba/dev/wt-72-p10/p10/splash-chat.new`.
