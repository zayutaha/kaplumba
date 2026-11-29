# T6a — mapped expert planes through production MoE (2026-11-29)

## Setup

- Splash source worktree: `/tmp/inkling-m64-prefill-t1-final`
- Source change commit: `e9abfa9`
- Build linked against `/tmp/inkling-m64-prefill-t1-build/engine/libsplash.a` and the installed production Splash metallib. Local `xcrun metal` is unavailable, so existing production libraries were used unchanged.
- Fixture: Inkling routed MoE shape (`H=2304`, `I=1152`, `E=128`, top-8), AF4G64 expert planes, 1,024 BF16 rows.
- Same production `MoE::plan` M32 graph and identical routing/input for anonymous and `MAP_SHARED` wrapped expert planes.

## Results

- Output: bitwise equal and nonzero.
- 12 paired warm runs, alternating order; final run median: anonymous **18.5221 ms**, mapped **18.5283 ms**, ratio **1.0003**.
- Deliberately flipped one mapped output bit. The equality guard returned exit 1 with `mapped MoE mismatch: nonzero=1 exact=0`.
- Combined-fixture peak `phys_footprint` from `/usr/bin/time -l`: **1,465,485,256 bytes**. Both backing copies coexist in this process, so this number cannot establish a memory difference.

## Limits and decision

This validates exact output and warm production-kernel timing only. It does not measure isolated backing footprint, cold SSD reads, host-wide physical memory, or full-model speed. The 1,024-row fixture routes broadly and is not representative of sparse single-token expert residency. Do not integrate the mapped path into the service or claim progress toward 8 GB from this result alone. T6b must measure anonymous-only versus mapped-only backing, sparse routing, host memory pressure, and cold/page-fault behavior first.

## Reproduction

```sh
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/gguf_moe_benchmark.mm /tmp/inkling-m64-prefill-t1-build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o /tmp/inkling-m64-prefill-t1-build/engine-tests/gguf-moe-benchmark
/usr/bin/time -l /tmp/inkling-m64-prefill-t1-build/engine-tests/gguf-moe-benchmark /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash.metallib compare-m64 1024
/tmp/inkling-m64-prefill-t1-build/engine-tests/gguf-moe-benchmark /Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash.metallib compare-m64 1024 sabotage
```
