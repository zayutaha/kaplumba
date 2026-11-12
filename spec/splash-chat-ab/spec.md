# splash-chat-ab
## Goal
Measure whether the new splash-chat (stack engine) is faster than the old one (~/.kaplumba/bin/splash-chat.bak-stack), after aligning the new one's settings with the measured stack config.
## Steps / requirements
R1 In ~/.kaplumba/bin/splash-chat set SPLASH_EXPERT_READ_AHEAD=baseline and SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 (as in ~/.kaplumba/bin/splash-fast and spec/splash-deep-lookahead-default bench BASE_ENV). If SPLASH_VERIFY_SEQUENTIAL_SAMPLED conflicts with ADAPTIVE, use the bench's choice. Keep a copy of the pre-edit file (splash-chat.bak-wire).
R2 A/B: old (splash-chat.bak-stack) vs new (splash-chat), ABAB×3 interleaved, each run a fresh engine launch, prompt "Write a long paragraph about the history of science." nothink preset (recommended sampling), ~1024 tokens if the script allows max tokens, else the longest reply; record tg/s per run from the [N tok · ... tok/s] line. Drive the chat non-interactively (pipe prompt then /exit), as the previous wiring agent did.
R3 If new is not faster than spread, also try new with R1 reverted (A/B one round) to see if the settings mattered.
## Restrictions
One model process at a time (scripts use the shared lock; never wrap in an outer lockf). Kill only own PIDs. No other changes.
## Acceptance
evidence/ab.md: table of runs, medians, spread, verdict in plain words. Final splash-chat uses whichever config is fastest.
