# Implementation notes (inkling-32k-footprint)

Environment facts (2026-11-30):
- Live Studio backend: PID 47859, port 9321, holds the engine lock via lockf PID 47858 on /private/tmp/claude-501/kaplumba-disk.lock. Do not start a second model process while it runs.
- Earlier measurements (from spec/inkling-kv-reuse-efficiency and spec/inkling-active-kv-lossless): footprint 11.69 GiB at 614 tokens and 12.96 GiB at 8192 tokens (via /usr/bin/time -l, phys_footprint). Idle KV allocated 2.14-2.30 GB with 627 cache pages, 288 full and 339 slim pages.
- Codex's disk-window patch is applied uncommitted in /private/tmp/imt-prefill-wt (runtime/engine/*). Its logging line is not gated (KV_COPY_AUDIT in snapshot()). Gate it before any measured run.
