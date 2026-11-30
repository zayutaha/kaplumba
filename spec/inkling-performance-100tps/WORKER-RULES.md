# Worker rules — Inkling joint speed and memory feasibility

1. Read `spec/inkling-performance-100tps/spec.md`, `plan.md`, `tasks.md`, and `implementation_notes.md`; the spec is authoritative.
2. Complete the explicitly named T3 or T5 task only; write only its named report under `spec/inkling-performance-100tps/research/`.
3. Read-only work: do not edit product source, build, test, benchmark, load a model, start/contact any server, contact ports 9321/18821/18826, or use gpujob.
4. Do not stage, commit, reset, checkout, or modify any other file.
5. No weight/KV changes, quantization, sampler/distribution changes, extra hardware, cloud, or other model. Avoid treating parameter-file size as a proven minimum resident set unless you prove that pages cannot be evicted while preserving the target behavior/speed.
6. Cite exact paths and line numbers. Separate measured facts, source facts, derived bounds, and unknowns. Challenge the 8 GB memory accounting and explain how KV and shared model-file pages can be measured without omission or double-counting.
7. Treat all three goals as simultaneous: 100 tok/s sampled decode, 1,000 tok/s cold prefill through 16K, and no more than 8,000,000,000 bytes active whole-stack memory excluding only measured KV. Rank candidate routes using existing Inkling-specific evidence; do not invent projected gains.
