# Implementation notes — spec 83
- T1: fused file ~/.kaplumba/models/splash-iq3-abliterated/IQ3_S/fused83-00001-of-00002.gguf (55063444704 B). Original untouched. split.tensors.count patched 1224->1176.
- First A/B attempt killed by gpujob memory guard (box at 13 GB used before load); run69 orphaned its server, which auto-restarted the engine; run_ab.sh trap on TERM did not exit. Fixed: trap "restore; exit 1", cleanup of port 19069 after each step. Orphaned queued jobs from attempt 1 ran later -> evidence/ab-orphan (arm labels unreliable, all ran on the original link).
- Result: 2 reads instead of 3 per expert made no measurable difference (~11.3 tok/s both). Each piece is 0.6-0.9 MB, already SSD-efficient. Verdict: KILL.
