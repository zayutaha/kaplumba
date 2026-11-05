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
