# Implementation notes (inkling-kv-half-32k)
- 2026-12-01: worktrees ~/.kaplumba/work/kvhalf-a (branch kvhalf-a, 85f6ee2 = 3becb28 + disk-window patch, copy at spec/inkling-active-kv-lossless/disk-window-codex.patch) and ~/.kaplumba/work/kvhalf-b (detached 3becb28), both from splash-profile-src.
- Live Studio: splash-1.7.3 serve-native, port 9321, lanes 2, bf16, ctx 65536, expert 8G, cache disk 4G; lock via lockf on /private/tmp/claude-501/kaplumba-disk.lock.
