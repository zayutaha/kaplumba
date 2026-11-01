# T7.3w — Expert-cache headroom under `F_NOCACHE`

Date: 2026-11-02 local. All speed values below come from the native `/status` per-request decode counter, excluding TTFT. SSE event timing is retained only as a diagnostic.

## Question and setup

Does increasing `--expert-memory` from 9,200M to 9,500M improve decode enough to justify its memory cost with `SPLASH_WEIGHT_NOCACHE=1`? The binary was pinned to Splash source commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`, SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; the resolved IQ3_S layout, 83-token prompt, greedy seed 42, 128 output tokens, INT8 KV / FP32 state, DFlash/refit-8, ARC/isolated pools, overlap/staged MoE, bounded:1, one prefetch candidate, and 8 ahead readers were held fixed. Capture-time physical-device sampling was disabled.

Both cache settings used `--max-context auto` after the explicit 8,192-token launch failed at 9,500M. The 9,200M server selected 32,761 tokens and had SSD-backed KV available. The 9,500M server selected 8,185 tokens; startup said the 113 MiB state-staging allocation would not fit, disabled SSD KV, and every prompt reported zero cached tokens. Therefore the 9,500M results are cold-request measurements; a matched warm comparison is not possible under this configuration.

## Native decode results

| Expert memory | Request state | Native rate (tok/s) | Context / KV behavior |
|---:|---|---:|---|
| 9,200M | cold A1 | 11.356 | 32,761; SSD KV available |
| 9,200M | warm A1 | 11.160 | 64 cached prompt tokens |
| 9,500M | cold B1 | 12.431 | 8,185; no SSD KV |
| 9,500M | cold B1 | 11.789 | 8,185; no SSD KV |
| 9,200M | cold A2 | 11.992 | 32,761; SSD KV available |
| 9,200M | warm A2 | 11.592 | 64 cached prompt tokens |
| 9,500M | cold B2 | 11.579 | 8,185; no SSD KV |
| 9,500M | cold confirmation | 11.366 | 8,185; no SSD KV |
| 9,500M | cold confirmation | 12.479 | 8,185; no SSD KV |

The 9,200M cold median is 11.674 tok/s (n=2). The five 9,500M cold readings have median 11.789 tok/s (n=5), a 1.0% median difference, with a 11.366–12.479 range that contains the 9,200M readings. This is not a supported throughput improvement. The 9,500M arm has no warm observations because it cannot retain the prompt KV. Every completed output has 715 bytes of reasoning text and SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`.

## Memory and decision

During the final 9,500M confirmation server, `footprint` reported peak `phys_footprint` 17,447,325,992 bytes (16.25 GiB), below the 18 GiB guard. Swap used remained 2,943.56 MiB from before to after that process. `/status.memory_pressure` was `warning`; the server logged `Memory: growth paused`. Earlier 9,500M snapshots peaked at 17,447,833,848 bytes. These observations establish that the tested process stayed under the guard, but do not establish comfortable system headroom.

**Decision: reject 9,500M and retain 9,200M.** The registered keep condition required replicated warm improvement over the 9,200M spread and resource gates. 9,500M cannot provide warm KV reuse, does not improve cold throughput beyond measurement spread, and cuts advertised context from 32,761 to 8,185 tokens while disabling SSD KV staging. The extra 300M cache allocation is not justified. This closes only the cache-headroom question; throughput remains about 11 tok/s, far below 50.

## Artifacts and limits

This directory contains native receipts and exact raw SSE bodies for the 9,200M and 9,500M requests, the captured status snapshots, campaigns, and 9,500M footprint/swap snapshots. `r3b` was captured without the native-status option; its 11.579 tok/s value is independently recovered from its before/after `/status` snapshots (11,054.656 ms for 128 tokens). The later two-request confirmation used the native-status capture option directly.

The comparison is about expert-cache sizing under this launch profile. It does not identify physical SSD bandwidth, prove memory-pressure safety in other host states, or explain the remaining roughly 4.5x gap to 50 tok/s. Next work must target causal demand-readiness/host-gap reduction rather than cache size or timing interpretation.
