# T1i temporary SSD cache feasibility — 2026-11-29

The source-matched Splash engine supports the existing exact-state/KV SSD cache tier, but the temporary volume does not have enough free space to use it safely.

## Baseline before the candidate

The running service used `--max-cache-disk 0`, 8 GiB expert cache, BF16 KV, max-context 17,408, and 17 GiB memory limit. `/status` reported 22 state-cache evictions, 7 lost-state misses, 0 disk hits/writes, and 0 disk capacity. Engine `memory_actual.current_bytes` was 13,401,620,480; this is an engine counter, not the OS `phys_footprint` acceptance measurement.

## Candidate launch and rollback

Temporarily relaunched the same model/binary with `--max-cache-disk 1G --max-cache-disk-writes 1G`, keeping all other model and KV settings fixed and leaving persistent cache off. Startup reported 1.0 GiB configured but **0.0 GiB effective capacity** because the temporary volume had 1,758,031,872 bytes free and Splash reserves the first 10 GiB. `/status` confirmed `limit_bytes:0`, `used_bytes:0`, zero disk reads/writes, and `persistent:false`. No prompt was sent in this ineffective configuration and no cache file was written.

The original service launch was restored with `--max-cache-disk 0`. Verified `/status.ready:true`, unchanged engine build id `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, one model process, and Studio gateway HTTP 200. Restored service memory counter was 12,977,618,944 bytes current and 13,296,762,880 peak. These fresh-process counters are not an A/B memory or speed result.

## Result

SSD state offload could not be exercised because the existing volume lacks the required free-space headroom. No user files were deleted and the volume safety reserve was not reduced. Revisit only after ordinary cleanup creates at least 10 GiB free on the current volume; do not use external hardware. This does not fix the cache misses and does not change the previous performance results.
