# implementation notes (splash-overlap-audit)
- Research only. No model runs, no engine processes, no edits outside this folder.
- Engine refs read in ~/.kaplumba/dev/wt-stack (agent/stack, 61474c7): runtime/ops/MoE.hpp:112,122,147-150,437-450; runtime/model/ExpertLookahead.hpp:3-27; runtime/model/Qwen4ExpTarget.cpp:316-318,406; runtime/model/ExpertStore.cpp:1014,2071; runtime/metal/abi/ExecutionGeometry.h:6,46.
- Timeline is inferred from counters; no per-read trace exists. Trace flag not built.
- Free-rider tau estimate is a model with assumed q2/f values; not measured.
- Recommended next step (not run): per-demand-load issue/complete timestamps in a separate worktree, then one arm-c run via spec/splash-ssd-stall-rootcause/bench/ssd_run.py.
