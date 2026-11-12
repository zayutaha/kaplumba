# notes
- Backup: ~/.kaplumba/bin/splash-chat.bak-stack (pre-edit copy).
- Engine frozen at ~/.kaplumba/bin/stack/ (copied from dev/wt-stack/build; binary reads splash.config and metallibs beside it).
- Server package still ROOT=~/.kaplumba/dev/wt-stack (not frozen); later edits to that worktree's server/ would affect chat.
- MODEL_DIR kept (Application Support selections dir); loads fine with stack engine.
- A1 run: `printf 'Say hello...\n/exit\n' | splash-chat --greedy --max-tokens 64`: ready in 32s, 8 tok 10.8 tok/s, log has [lookahead] depth 1 used=291 late=7. Note: splash-fast uses SPLASH_EXPERT_READ_AHEAD=baseline and SPLASH_VERIFY_ADAPTIVE_SAMPLED; splash-chat kept its own bounded:4 / SEQUENTIAL_SAMPLED (spec: keep everything else).
- No `timeout` binary on macOS.
