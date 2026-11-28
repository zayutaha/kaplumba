# Implementation notes

- 2026-11-28: User raised the performance target to 100+ sampled decode tok/s and 1,000+ prefill tok/s, with no quality loss or memory increase.
- The live Studio model reports `local/inkling-2-mini`. The Splash server command currently uses `--max-memory 17G --max-context 17408 --kv-format bf16 --max-concurrent-requests 1 --max-cache-disk 0 --expert-memory 8G`. The resolved diagnostic model path must be recorded by T1/T2; do not modify it.
- Keep one model process. The existing Studio gateway remains on 18821, forwarding to the existing Splash process on 9321. Do not load another engine for this work.
- Current web chat samples seen during UI acceptance were 60.5, 64.0, 75.0, and 81.2 tok/s on short answers; these are incidental, not a controlled performance baseline. Prefill target is not yet benchmarked.
