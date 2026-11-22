# Worker rules (spec 81). Read all of this first.
1. Your task is spec/ideas-25tps/81-neuron-steering-feasibility/spec.md. The spec is the instructions.
2. Write ONLY spec/ideas-25tps/81-neuron-steering-feasibility/bench/ and spec/ideas-25tps/81-neuron-steering-feasibility/evidence/ inside this worktree.
3. Never edit engine source, never build, never load the TARGET model, never run splash/server binaries or gpujob. Loading the small drafter (one copy, <4 GB RAM) and Python analysis on the data files are allowed.
4. Never run git commands that change anything (no commit, add, checkout or reset).
5. No new hardware ideas. Verification stays exact; only the drafter is steered.
6. Big files (.jsonl, logs, traces): never read them whole; use head/grep or a short script.
7. Every number is labelled MEASURED (path:line) / DERIVED / GUESS.
