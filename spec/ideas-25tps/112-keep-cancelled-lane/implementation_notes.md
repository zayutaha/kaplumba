# Spec 112 implementation notes

## 2026-11-28 — blocked: no faithful engine source for stack-s110

- stack-s110's source (`agent/110-proj-overlap`, `e9f7a3e`, worktree `wt-110-proj-overlap`) is no
  longer on disk (worktree cleaned up after deployment; the commit is in no repository here).
- The only engine source, `~/.kaplumba/dev/wt-rebuild` (snapshot "agy wt-rebuild reconstruction
  (with s111 batch changes)", 39749bf), is not equivalent to stack-s110 for the splash-chat config:
  - MEASURED `build-base/splash` (built 2026-11-27 from wt-rebuild): fails at load,
    `maximum_prefill threw: missing Metal function: gguf_prefill_q80_n16_split_a`.
  - MEASURED `build-recon/splash` (this spec: wt-rebuild unmodified, `make BUILD=build-recon`
    with the system Metal toolchain cryptex, metal 32023.922): load hangs after "Long requests keep
    their KV…" (before `[mlock]`), `native ReadyEvent timed out` after 10 min.
  - MEASURED stack-s110's splash.metallib has 0 occurrences of `gguf_prefill_q80_n16_split_a`;
    build-recon's has 3: the reconstruction requests kernels stack-s110 does not have.
- No Xcode is installed; `xcrun` cannot find `metal`. The Metal toolchain is a mounted cryptex:
  `/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin/{metal,metallib}`,
  passed as `make METAL=… METALLIB=…` with `SDKROOT=$(xcrun --sdk macosx --show-sdk-path)`.

## Identity baseline (run112.py identity S110)
- S110: short `bac214fdd07c8300b9e19d3bb5ec935a` (matches spec 110's recorded short MD5),
  chat4 `c848e74d18c1824412fbf638f401e594`, mid/paste5k `bafd7322c6e97d25b6299b5d6fe8920b`,
  peak_fp 10.777 GiB. (Corpus: wt-rebuild runtime/ sources; ~/.kaplumba/dev/prefill-corpus is gone.)

## The change (ready, not applied)
- Engine: `bench/apply_keep_cancelled.py` patches `Engine::keepEligible` so that
  `SPLASH_KEEP_CANCELLED_LANE=1` allows `Cancelled` (all other conditions unchanged). Reverted from
  wt-rebuild; apply to the real s110 source once restored.
- Server: `server/backend.py` in wt-rebuild (branch studio-ui) remembers a cancelled reply's tokens
  under the same flag (default off; no effect without the engine half).

## Next
Restore the s110 source (or rebuild the 110 worktree from its recorded patches), then run
`run112.py identity S110 LANE_OFF LANE_ON` and `run112.py stop LANE_OFF LANE_ON`.
