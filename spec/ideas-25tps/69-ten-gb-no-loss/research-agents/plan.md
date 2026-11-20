# Plan — parallel research, three disjoint owners
- Agent A (kernel/compute): find compute-side reductions per token at fixed slots.
- Agent B (cache/policy): find a causal eviction/prefetch policy capturing the 21-point
  Belady gap at 2,736 slots; offline simulation only.
- Agent C (config/flags): inventory every env/CLI knob in the engine and prior specs;
  find any untested zero-RAM speed lever.
Coordinator synthesizes, runs any confirming benchmark, and commits. No agent edits splash-chat.
