# Worker rules (spec 80). Read all of this first.
1. Your task is spec/ideas-25tps/80-drafter-retrain-pilot/spec.md. The spec is the instructions.
2. Write ONLY inside spec/ideas-25tps/80-drafter-retrain-pilot/ (W1: prompts/, collect/, evidence/w1.md; W2: trainer/, evidence/w2.md) in this worktree. Reading ~/.kaplumba/data and ~/.kaplumba/models is allowed; writing is allowed only under ~/.kaplumba/data/draft-ft80/ (scratch outputs).
3. Never edit engine source, never build, never load the model, and never run splash/server binaries or gpujob. Python analysis scripts on the data files are allowed.
4. Never run git commands that change anything (no commit, add, checkout or reset).
5. No new hardware ideas. No idea that changes outputs (verification must stay exact).
6. Big files (.jsonl, logs, traces): never read them whole; use head/grep or a short script.
7. Every number is labelled MEASURED (path:line) / DERIVED / GUESS.
