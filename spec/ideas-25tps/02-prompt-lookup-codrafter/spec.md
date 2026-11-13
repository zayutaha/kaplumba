# 02 prompt-lookup-codrafter — a free second drafter for copy-like spans
## Goal
Chats repeat: code identifiers, quoted phrases, lists, the user's own words. For those spans the continuation is
already in the context. Prompt-lookup decoding proposes it at zero model cost; acceptance on copy spans is ~90%+
per token and blocks can be long (8). DFlash stays for everything else. Target: tau 2.7 → 3.5+ on mixed chat,
far more on code; no training, no memory, exact.
## Restrictions
Exact (verify-gated); no memory increase (matcher is O(context) ints); no change to DFlash weights.
## Requirements
R1 Matcher finds longest n-gram (n≥2) in context equal to the last tokens; proposes up to B following tokens.
R2 Switch policy per step: use lookup proposal when match length ≥ L_min, else DFlash. R3 Exact acceptance with the
proposal distribution recorded honestly (one-hot or mixed). R4 Report tau and tg/s on: prose chat, code edit,
"summarize this text" (3 prompts each, ABAB).
## Acceptance
No tg/s loss on prose; ≥+15% tg/s on code/summarize; identical greedy output; committed.
