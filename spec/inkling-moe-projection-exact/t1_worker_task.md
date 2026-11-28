Read `spec/inkling-moe-projection-exact/spec.md` and its profile references first; the spec is the task.

Complete T1 only. Inspect the exact Splash C++/Metal source checkout, the M8/M32 gate/up and down kernel instantiations, and relevant unit tests. Find one plausible scheduling/occupancy change that preserves each output's K-step order and rounding bit-for-bit. Verify whether the proposed test reaches the exact production pipeline names and identify a sabotage point that would make it fail. If no safe candidate exists, recommend no code change.

Write `spec/inkling-moe-projection-exact/t1_source_audit.md` with exact path/line citations, measured/source/derived labels, changed file ownership suggestion for T2, memory risk, and a precise focused test/build command. Read-only only: no edits to runtime source, no build/test/GPU/model/service access, and no git state changes.
