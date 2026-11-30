# Implementation notes

- User requested that academic questions trigger web search first, with the answer explained using proper sourced steps rather than solved from memory. User confirmed this applies to all academic questions and that the model should keep searching until steps are sourced.
- Existing Search toggle remains the user's control over web access; no availability behavior changes are in scope.
- Runtime gateway is supervised by `~/.kaplumba/bin/studio-model-manager`; restart that process to reload `studio_tools.py` safely. At start of task, the current original Inkling model is ready on port 9321 and manager API is on 18822.
- T1 (commit `a336f16f`): `GUIDANCE["search"]` now routes academic questions to search, sourced steps, clear explanation, and citations; ordinary facts retain the prior search-only-if-recent-or-uncertain rule. The skill now allows follow-up searches when the best pages lack worked steps and forbids unsupported derivations. Static Node assertions and `git diff --check` passed. The revised assembled prompt remains fixed and is approximately 890 characters (about 186 more than the currently served 704-character guidance).
