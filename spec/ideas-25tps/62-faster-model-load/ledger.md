# T1 load ledger

Measured with the launcher's `ENGINE_ENV` and `start_server()` from `~/.kaplumba/bin/splash-chat`, with the worktree's `build-62/splash`. The harness sends a 39-token first prompt using the same `/v1/chat/completions` SSE path and `nothink` request preset. Three warm relaunches: `warm-correct-1..3`; cold attempt: `cold-proxy`.

## Phase ledger

Times are milliseconds. Warm spread is max minus min across the three warm runs. Trace timestamps are monotonic within each process; phase durations are combined in this table. `Process exec + launch remainder` includes the directly measured harness startup (~3 ms) and the derived remainder needed to cover work between process traces; it is not an independently measured kernel exec duration. `Python imports` starts at the first statement of `server.py`; interpreter work before that point is part of the launch remainder. Extra server/native setup rows are shown because they account for real startup work between the named phases.

| Phase | Warm median (ms) | Cold-proxy (ms) | Warm spread (ms) |
|---|---:|---:|---:|
| Process exec + launch remainder (derived) | 2,470.3 | 2,412.1 | 398.7 |
| Python server imports | 883.2 | 897.6 | 33.4 |
| Python server setup before engine spawn | 592.1 | 605.6 | 25.8 |
| Metallib load + initial pipeline | 63.5 | 62.9 | 14.6 |
| Native load planning | 11.1 | 11.6 | 1.5 |
| Model file open/read/load (weights) | 3,161.4 | 3,106.6 | 374.3 |
| Arena allocation | 7.5 | 5.7 | 7.2 |
| Expert slot fill | 0.019 | 0.018 | 0.025 |
| Additional Metal pipeline compilation | 41.0 | 43.3 | 3.6 |
| Warmups | 8,855.8 | 8,920.8 | 22.0 |
| First prefill to first visible stream data | 2,955.2 | 2,953.6 | 75.2 |
| First token streamed (marker after SSE write) | 0.0 | 0.0 | 0.0 |
| **Launch to first streamed token** | **19,010.5** | **19,019.8** | **73.0** |

Warm phase medians sum to **19,041.1 ms**, versus the measured total median **19,010.5 ms**: **30.6 ms gap (0.16%)**. Cold-proxy phase sum is **19,019.8 ms** versus **19,019.8 ms** measured (0.0 ms gap); the launch remainder is derived from the total, so this cold reconciliation is not independent. Both are within the 5% check. The warm reconciliation sabotage and failure message are in `evidence/t1/sabotage.txt`.

The first launch was not truly cold. `/usr/sbin/purge` was attempted through `gpujob` and returned `Unable to purge disk buffers: Operation not permitted`; no sudo was used. The reported cold-proxy run followed about two minutes without a T1 model run, but another queued GPU job ran before it. Treat it as **cold-proxy, not true cold**.

## Ranked ideas

Estimates are per idea and overlap; do not add them. Every candidate must preserve bitwise-identical output, add no running memory, and stay within the spec's 500 MB idle-memory ceiling.

1. **Small idle helper to warm launch-critical files.** Relevant paths: [`server/runtime.py:521`](/Users/zayaantaha/.kaplumba/dev/wt-62/server/runtime.py:521), [`runtime/engine/RuntimeResources.mm:911`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/engine/RuntimeResources.mm:911). Expected saving: **GUESS, 0–1,500 ms** of launch remainder and/or weight reads; the 2,470 ms remainder is derived and includes unknown dispatch/exec work. Exactness: cache residency only; model bytes and execution order must stay unchanged, with bitwise-identical output. Memory: no running-memory rise; idle resident use at most 500 MB.
2. **Parallel weight reads.** Relevant paths: [`runtime/model/SsdReaders.cpp:16`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/SsdReaders.cpp:16), [`runtime/model/WeightSource.cpp:30`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/WeightSource.cpp:30). Expected saving: **GUESS, 100–700 ms**, from the measured 3,161 ms weight phase; the launcher already configures eight SSD readers. Exactness: read scheduling only; preserve bytes and tensor order for bitwise identity. Memory: reuse the existing reader/staging budget; no running-memory rise; idle rise 0 MB.
3. **Trim server imports and startup imports.** Relevant paths: [`server/server.py:33`](/Users/zayaantaha/.kaplumba/dev/wt-62/server/server.py:33) and [`server/server.py:38`](/Users/zayaantaha/.kaplumba/dev/wt-62/server/server.py:38). Expected saving: **GUESS, 100–400 ms** of the measured 883 ms import phase. Exactness: startup-only import deferral/removal with unchanged request behavior; bitwise-identical output. Memory: no running-memory rise; idle rise 0 MB.
4. **Metal binary archive / pipeline cache.** Relevant paths: [`runtime/metal/MetalBackend.mm:282`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/metal/MetalBackend.mm:282), [`runtime/metal/MetalBackend.mm:1080`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/metal/MetalBackend.mm:1080), [`runtime/metal/MetalBackend.mm:2077`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/metal/MetalBackend.mm:2077). Expected saving: **DERIVED upper bound, 104 ms** (63.5 ms initial metallib/backend stage plus 41.0 ms measured later pipeline compilation); actual cache benefit may be smaller. Exactness: same metallib functions and pipelines, bitwise-identical output. Memory: persistent archive on disk; no running-memory rise; idle resident rise 0 MB.
5. **Background or lazy expert fill.** Relevant paths: [`runtime/model/ExpertStore.cpp:3098`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/ExpertStore.cpp:3098), [`runtime/model/ExpertStore.cpp:3949`](/Users/zayaantaha/.kaplumba/dev/wt-62/runtime/model/ExpertStore.cpp:3949). Expected saving: **GUESS, 0–50 ms**; startup slot fill measured only 0.019 ms because this configuration streams routed experts, so first-request impact was not isolated. Exactness: identical expert contents, slot mapping, and execution order; bitwise-identical output. Memory: keep the same arena and staging capacity; no running-memory rise; idle rise 0 MB.

## Verification and evidence

- Required build completed through `gpujob`; the runner log is `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794935464652-71707-l62.log`.
- Warm harness numbers appear in runner logs: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794934521772-56386-l62.log`, `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794934647471-57305-l62.log`, and `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794934738491-58273-l62.log`.
- Cold-proxy number appears in `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794935299097-69925-l62.log`.
- Trace-off run appears in `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794934822265-58901-l62.log`; grepping both its runner output and server log found no `SPLASH_LOAD_TRACE` lines.
- Purge attempt runner log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794931873302-23611-l62.log`.
- Raw per-run harness and server logs, trace-off logs, purge result, and sabotage output are under `evidence/t1/`.
