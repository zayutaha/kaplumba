# plan.md: PLE read path research

Method: grep and targeted reads of `~/.kaplumba/dev/wt-stack` (C++/ObjC engine; the tree is not Rust),
then the spec-20 evidence in `~/.kaplumba/dev/wt-gap20/spec/ideas-25tps/20-missing-33ms/evidence/`.

Touchpoints read:
- `DEVELOPMENT.md:285-327` PLE table streaming: layout, cache policy, staging, reads.
- `runtime/model/Qwen4Exp.hpp:91-94` PLE geometry (pleLayer=1, pleNgram=3, heads per n-gram=8, head dim=160).
- `runtime/model/QwenHybridLayout.hpp:162-165` pleHeads and pleWidth formulas.
- `runtime/model/Qwen4Steps.cpp:380-462` verify hash and host stage; prefill stage at 289.
- `runtime/model/SparseRowStore.cpp:125-131, 303-308, 388-449` cache sizing, per-row read, stage path.
- `runtime/model/Qwen4ExpTarget.cpp:593-594` PLE prefetch sizing (prefill only).
- `runtime/model/ExpertStore.cpp:1899, 2927-2930, 3561-3596` expert RD trace and cycle hooks.
- `runtime/engine/RuntimeResources.mm:393-398` the "streams from its file" log line.
- Evidence: `five-bucket-table.md`, `per-cycle-table.txt`, `server-cycle-trace.log`, and `dev/gap20-harness/splash_gap20.py:63`.

Mapping requirement to source: R1 to DEVELOPMENT.md and Qwen4Exp.hpp; R2 to Qwen4Steps.cpp and SparseRowStore.cpp;
R3 to Qwen4Steps.cpp:397-409; R4 to SparseRowStore.cpp and the trace log line; R5 to SparseRowStore.cpp:439-449
and DEVELOPMENT.md; R6 to the evidence files; R7 to the report.
