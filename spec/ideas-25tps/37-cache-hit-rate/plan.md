# plan
- Simulator: spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb (Ruby). Copy to ~/.kaplumba/scratch/r37/ and extend
  there (no Python in repo; Ruby/JS scripts stay outside repo). Run with nice -n 19.
- Traces: ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl; ~/.kaplumba/scratch/bogus0/trace1k/routes.jsonl; check
  spec/splash-expert-cache-predictor-99 evidence for more.
- Engine: ~/.kaplumba/dev/wt-stack runtime/model/ExpertCachePolicy.hpp, SlotRecycler.cpp, ExpertStore.cpp.
- Bench: spec/ideas-25tps/34-memory-split/bench (footprint in bytes) or spec/splash-gpu-step-diet/bench.
- Note: if spec 34 (memory split) has been deployed by then, the ABAB baseline is the new launcher config.
