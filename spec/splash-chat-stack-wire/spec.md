# splash-chat-stack-wire
## Goal
Make ~/.kaplumba/bin/splash-chat run the agent/stack engine (packed layout + 1-layer partial-sum lookahead, ~16 tok/s) instead of ~/.kaplumba/bin/best.
## Restrictions
Keep everything else in splash-chat (presets, commands, keep-lane, idle replay, sampler env) unchanged unless incompatible. Back up the old file first (splash-chat.bak-stack). One model process at a time; use the shared lock already in the script. No memory increase.
## Requirements
R1 Engine binary = ~/.kaplumba/dev/wt-stack/build/splash; server package ROOT = ~/.kaplumba/dev/wt-stack (verify server/ exists there; if the old best-root server is required, explain why). Better: copy binary+metallibs to ~/.kaplumba/bin/stack/ so later worktree rebuilds don't change chat.
R2 Env adds SPLASH_LOOKAHEAD_PARTIAL=1, SPLASH_LOOKAHEAD_REUSE_DOWN=1 (keep SPLASH_EXPERT_PACKED).
R3 Model dir: keep current MODEL_DIR if the stack engine loads it; reference launcher ~/.kaplumba/bin/splash-fast shows a known-good command.
## Acceptance
A1 `splash-chat --greedy` style non-interactive check (pipe one prompt + /exit) prints a real reply; server log shows "[lookahead]" lines and no errors.
A2 Engine shut down afterwards; old backup present.
