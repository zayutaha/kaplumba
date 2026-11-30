Read `WORKER-RULES.md` first.

Complete T3 only from `spec/inkling-performance-100tps/tasks.md`. Read the full spec, plan, tasks, and implementation notes. Produce `spec/inkling-performance-100tps/research/memory-speed-feasibility.md`.

Audit the already captured T2 evidence, the live-runtime configuration as recorded in process metadata/evidence without contacting a running service, and the relevant measured Inkling memory/cache/prefill/decode work. Determine:

- What the current numbers establish and what they do not establish about the 8 GB non-KV target.
- A sound macOS measurement method for total active backend + gateway memory, including resident model-file pages once and subtracting only actual KV allocation. Explain limitations of `phys_footprint`, `/usr/bin/time -l`, status counters, and mapped/file-cache accounting as applicable.
- Whether there is a provable lower bound that conflicts with the memory target while keeping exact weights, or whether weights can be evicted/streamed without violating the speed target. Quantify only bounds supported by measurements or source.
- Which past Inkling-specific tests show how lower memory/cache affects decode, prefill and output behavior. Reject incompatible quality-loss approaches.
- The most promising next implementation task(s) that can move all three targets together. Cite exact paths/lines and state expected metric, risk, proof gate, and unproven assumptions.
- A safe, single-model-process A/B sequence for the first implementation and final acceptance.

Do not benchmark or load a model. Do not modify any file except the requested research report. Run `git diff --check -- spec/inkling-performance-100tps/research/memory-speed-feasibility.md` and finish with a short status summary. Do not commit.
