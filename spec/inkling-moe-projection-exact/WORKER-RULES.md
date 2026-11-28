# Worker rules — Inkling MoE projection

1. Read `spec/inkling-moe-projection-exact/spec.md`; it is the source of instructions.
2. For T1, write only `spec/inkling-moe-projection-exact/t1_source_audit.md`. T2 file ownership will be separately specified after coordinator review.
3. T1 is read-only: do not edit product source, build, test, load a model, run a GPU benchmark, start/contact a service, or use gpujob.
4. The active Splash C++/Metal checkout is identified in the spec and notes. The Rust `crates/engine` profiler is not the served implementation; use the Splash source paths named in the spec.
5. No quality loss, changed arithmetic, output rounding, weights, KV, sampling or expert-memory cap. Do not propose extra hardware, cloud, or llama.cpp.
6. Cite exact source paths and line numbers. Distinguish measured profile values, source facts, derived ideas, and uncertainty. Report the exact test/build command and how it proves it calls the production pipeline.
7. Do not commit, stage, reset, or checkout changes.
