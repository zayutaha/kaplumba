# Implementation notes

- 2026-11-28: Spec created from the user's request. Keep one Splash process. Thinking-off is considered working per user's latest correction. Existing `/studio/tools` prompt now says one web-search query by default; this is already live and separate from this task.
- Current Studio gateway was restarted and is running on port 18821, forwarding to the existing healthy model at 9321. The running gateway was launched in exec session 19769 after the prior wrapper exited; do not launch another model process.
- Installed source files live outside the project checkout under `~/.kaplumba/bin/stack-s93/root/server/` and are not a Git repository. Worker results must be reviewed and copied into this live installation by the coordinator. The repo's `spec/` remains the auditable source of requirements/evidence.
- Existing UI setting handlers call `warm()` for reasoning-effort and speculative-prefill controls; the Thinking pill can apply a paired preset that resets all fields defined by that preset. The new task requires fixing and proving the exact behavior.
- Existing image drop handler is attached to `comp`, but the user reports it still fails. Reproduce with browser automation before changing it.
- Existing `/studio/tools` endpoint directly returns `GUIDANCE`; gateway process restart is required after `studio_tools.py` changes.
