# Default-copy (T16-T19)

## T16 re-verify + delete
- `lockf -k kaplumba-disk.lock shasum -a 256` (3m22s for both): fresh copy `~/.kaplumba/models/splash-iq3-defrag/...00001...gguf` = original `~/Downloads/...00001...gguf` = `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` = hash recorded in evidence/live-defrag-setup.txt (T11) and the model.json digest.
- Deleted only `~/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (186,621 extents, avg 0.28 MiB). Free disk (df -k, KiB avail): before 39,710,708 (37.9 GiB), after 93,245,304 (88.9 GiB).

## T17 re-copy with more free space
- `dd bs=64m` fresh copy -> `~/.kaplumba/models/splash-iq3/...00001...gguf`: 95.9 s (572 MB/s), sha256 = 4c1eb2ce... (equal). Free disk after: 39,700,596 KiB (37.9 GiB).
- Extent walk (bench/extent_walk.c, F_LOG2PHYS_EXT):
| copy | extents | avg MiB | median | min | max | <1 MiB |
|---|---:|---:|---:|---:|---:|---:|
| original (deleted) | 186,621 | 0.28 | 0.02 | | | 96.1% |
| first fresh copy (T11, kept) | 12,250 | 4.27 | 2.32 | 0.027 | 128.0 | 0.1% |
| re-copy with 88.9 GiB free (deleted) | 13,925 | 3.75 | 2.64 | 0.495 | 75.3 | 0.0% |
- More free space did not help: free-space total is not what bounds extent size on APFS; the allocator hands out the same few-MiB runs. The first copy has fewer extents and larger avg, so it wins. (The re-copy has a larger median and no <1 MiB extents, but the spec rule was fewer extents / larger average.)
- Loser deleted; winner `mv`ed to `~/.kaplumba/models/splash-iq3/` (same volume rename); re-walk after mv: 12,250 extents avg 4.27 MiB (identical). Shard 2 `mv`ed from ~/Downloads: sha not re-run (rename), size 28,800,138,432, 1,950 extents avg 14.09 MiB median 16.00 max 33.5, 0.3% <1 MiB (unchanged).

## T18 default path, durable
Old symlink targets (backup, before change):
- `~/Library/Application Support/Splash/models/.resolved/df8b34305bdf.../target/<IQ3_S shard N>` -> `/private/tmp/kaplumba-splash-ggufs/iq3/<shard N>` (both shards)
- `/private/tmp/kaplumba-splash-ggufs/iq3/<shard N>` -> `/Users/zayaantaha/Downloads/<shard N>` (both shards)
- B root (removed): `~/.kaplumba/models/splash-iq3-defrag/{root/.resolved/df8b.../target/*, ggufs/*}` -> `splash-iq3-defrag/<shard1>` + `~/Downloads/<shard2>`.
New: both `.resolved/df8b.../target/*` AND `/private/tmp/kaplumba-splash-ggufs/iq3/*` -> `/Users/zayaantaha/.kaplumba/models/splash-iq3/<shard N>` (`ln -sfn`; dangling check: `test -e` ok for both). The other .resolved hashes (IQ2_XS aeb4..., Q2_0 dc27...) still point to /private/tmp/kaplumba-splash-ggufs/{iq2,q2} (not touched; fragile on reboot).
- Caveat: `.resolved/df8b.../model.json` still records `/private/tmp/kaplumba-splash-ggufs/iq3/...` as the "path" of each target file (Splash log prints it). Not edited (Splash's own metadata; the symlinks are what the engine opens, proven by lsof below). If /private/tmp is wiped, model.json is stale but the .resolved symlinks resolve directly.
- Removed `~/.kaplumba/models/splash-iq3-defrag/` (B root, 55 GB file already moved out; only symlink dirs left).
Hardcoded-path grep (scripts/, spec/, crates/, scratch/, *.py *.sh *.c *.rs *.toml; evidence and reference excluded):
- `spec/splash-mtp-memory-lifetime/research-tools/run_mtp_decode_ledger.sh:11` -> `~/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-...` (a different model; not ours, not changed).
- `spec/splash-ssd-read-ceiling/bench/live_ab/live_ab.py:10-12` and `lsof_check.py:5` referenced ~/Downloads shards and the B root: FIXED (both tags A/B now use the default `ft.MODEL_DIR`; evict list = `~/.kaplumba/models/splash-iq3/*`).
- `spec/splash-cache-efficiency-ideas`: no hits in scripts. `scripts/`: no hits. `/private/tmp/splash-t1/five_theories.py` (outside repo, not ours) uses `.selections/67b8...` -> `.resolved/df8b...`, so it now reaches the new files via the repointed symlinks with no change. Other hits only in evidence/ logs (historical, untouched).

## T19 smoke test (default path, 128 outputs, arm ra-off, same binary 38942cbe / harness five_theories.py)
- lsof on the engine (pid 16585, bench/live_ab/lsof_check.py): fd 8r `/Users/zayaantaha/.kaplumba/models/splash-iq3/...00001-of-00002.gguf` (54,817,524,224 B), fd 9r `.../splash-iq3/...00002-of-00002.gguf`. Nothing under ~/Downloads or splash-iq3-defrag.
- Run (cold, evicted 0.00% resident before and after): **11.0 tok/s** (log), 11.13 calc, 128 tokens, TTFT 10.2 s, load 31.4 s, demand 250 MB/token, 2.78 GB/s, hit 70.4%, phys_footprint peak 19,255,153,128 B (17.9 GiB). Raw record: evidence/default-copy-smoke.json. Sanity only (n=1, 128 tokens), consistent with the B arm of T13 (10.8 tok/s at 1024).
- Operational gotcha: live_ab.py takes OUT as passed to `/usr/bin/time -o` with cwd = Splash root, so OUT must be an absolute path (a relative one makes `time` fail with "No such file", and the runner then waits forever).

## Final state
- Files: `~/.kaplumba/models/splash-iq3/{...00001-of-00002.gguf (54,817,524,224 B, sha256 4c1eb2ce..., 12,250 extents avg 4.27 MiB), ...00002-of-00002.gguf (28,800,138,432 B, 1,950 extents avg 14.09 MiB)}`. Free disk 93,242,272 KiB (88.9 GiB) at the end of T17, i.e. the deleted original's 51 GiB is now free (df 80% used).
