# Implementation notes

- User requested that academic questions trigger web search first, with the answer explained using proper sourced steps rather than solved from memory. User confirmed this applies to all academic questions and that the model should keep searching until steps are sourced.
- Existing Search toggle remains the user's control over web access; no availability behavior changes are in scope.
- Runtime gateway is supervised by `~/.kaplumba/bin/studio-model-manager`; restart that process to reload `studio_tools.py` safely. At start of task, the current original Inkling model is ready on port 9321 and manager API is on 18822.
