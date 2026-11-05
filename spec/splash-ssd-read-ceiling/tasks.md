# Tasks
- [x] T1 bench/ssd_ceiling.c (1c39f628)
- [x] T2 sanity incl. sabotage (6b0fd7ec) evidence/sanity*.txt
- [x] T3 full 3-rep sweep (6b0fd7ec) evidence/results.{csv,md}
- [x] T4 verdict: implementation_notes.md + spec.md acceptance
- [x] T5 extra scope: bench/ssd_probe.c, sequential baseline, system state, knobs, fragmentation A/B (evidence/probe.csv)
- [x] T6 (T-small-repack) bench/repack_test.c: build/verify/frag/replay/rand tool for a small fresh copy of 12 layers in two layouts (orig_layout.bin, repacked.bin) (e41c0fac; sweep mode added in T8)
- [x] T7 build the copies under ~/.kaplumba/scratch-repack-test (lockf), fsync, full byte verify vs shard, extent walk -- DONE (see commit below); verify PASS 6144 experts, sabotage (flipped 1 byte in each file) -> FAIL listing layer/expert; extents avg ~10 MiB
- [x] T8 replay arms A_today_frag/A_today_clean/B_clean/A_pipe2_clean/B_pipe2_clean/B_pipe4_clean: 1 fresh round + 3 aged rounds (>=20 min after write), random 2 MB test; evidence/small-repack.{csv,md}; also coordinator-requested raw k x in-flight sweep (fresh + aged) -- DONE
- [x] T9 verdict into spec.md + implementation_notes.md + evidence/small-repack.md; DELETE ~/.kaplumba/scratch-repack-test; confirm free disk -- DONE
