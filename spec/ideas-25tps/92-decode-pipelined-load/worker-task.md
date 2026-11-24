Read WORKER-RULES.md first. Then complete the spec at /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/92-decode-pipelined-load/ in this worktree
(~/.kaplumba/dev/wt-92-pipe). Build with: make BUILD=build-92 -j8 (own BUILD dir only). Do NOT load the model or run
splash/splash-chat (unit tests that do not load the model are fine). Never commit or stage. Do T1 FIRST: if the split
cannot be bitwise exact, stop and write why. Notes + task status to ~/.kaplumba/dev/wt-92-pipe/out92/notes.md. No new
hardware. Stop when T1-T5 are done or blocked; 5-line summary.
