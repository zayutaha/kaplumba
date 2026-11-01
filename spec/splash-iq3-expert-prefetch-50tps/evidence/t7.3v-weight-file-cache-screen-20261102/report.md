# T7.3v — OS page cache for streamed weights

## Result

`SPLASH_WEIGHT_NOCACHE=1` was faster than `=0` on this profile. The 128-token test used two serial A/B/A/B process pairs; each setting has two cold-start and two 64-token-prefix-warm runs. Warm rates:

| Setting | Meaning | Warm native tok/s | Median | Range |
|---|---|---:|---:|---:|
| `0` | OS page cache + `F_RDAHEAD` | 10.406, 10.463 | 10.434 | 10.406–10.463 |
| `1` | `F_NOCACHE` | 11.160, 11.176 | 11.168 | 11.160–11.176 |

No-cache was 7.0% faster on warm requests. The separate cold rates also favored no-cache: 10.727/10.739 versus 11.256/11.319 tok/s. These are per-request native `/status` output-token / decode-wall deltas, excluding TTFT. The capture client used `--storage-device none`; it did not synchronously sample the whole-device counter during generation.

A longer follow-up requested up to 1,000 tokens under each setting after the same 128-token prefix prime. Both naturally stopped at 584 tokens, with identical response text. No-cache measured 50,735.3 ms / 584 = 11.511 tok/s; page-cache measured 54,548.3 ms / 584 = 10.706 tok/s, a 7.5% gain. TTFT was 2.19 s and 2.02 s respectively and is excluded. The stop reason was natural EOS, not the requested cap.

All eight 128-token responses match exactly at the text level (715 bytes, SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`). The two 584-token responses also match (3,174 bytes, SHA-256 `fb58014687ad8f9493cc31faa848eac8e7f78ce1e1f31ed2dc6727870259049f`).

## Host work and source traffic

Adjacent expert status deltas for the first process pair:

| Setting/request | Expert host-step work | Demand source bytes | Prefetch bytes | Useful prefetch | Unused prefetch |
|---|---:|---:|---:|---:|---:|
| 0 cold | 8,540 ms | 23.557 GB | 5.629 GB | 2.836 GB | 2.794 GB |
| 0 warm | 8,904 ms | 23.993 GB | 5.962 GB | 3.166 GB | 2.797 GB |
| 1 cold | 7,988 ms | 23.534 GB | 5.707 GB | 2.915 GB | 2.792 GB |
| 1 warm | 8,121 ms | 23.855 GB | 5.763 GB | 3.091 GB | 2.672 GB |

Average host-step work fell 7.7%, while demand source bytes changed by about −0.7%. The counters do not attribute bytes to the physical SSD; they also do not divide host-worker sums into serialized wall time. All runs still reported `memory_pressure=warning`, and this test did not capture a per-run OS footprint or swap delta. This is a meaningful improvement to the measured profile, not a storage or resource acceptance claim.

## Configuration and provenance

- Source `/private/tmp/splash-s2-integrated`: `c096d3554518b9a104cc6b664f966c67af7f4c3e`; binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.
- IQ3_S target, INT8 KV/FP32 recurrent state, 9,200 MiB expert memory, 32 MiB PLE, context 8,192; DFlash, ARC/isolated, overlap/staged, bounded:1, prefetch limit 1, 8 ahead readers.
- Prompt SHA-256 `5ecf095c675197be371a2a77faff90d817a0a3ad059d97c3523711a3f3efedd6`; greedy seed 42. The only changed setting was `SPLASH_WEIGHT_NOCACHE`.
- `runtime/model/WeightSource.cpp:47–55` sets `F_NOCACHE` by default (and for value `1`); value `0` permits the OS page cache and enables `F_RDAHEAD`. The historical launch recipe explicitly forced `0`, overriding the source default. This evidence supports removing that override for this measured workload; it does not show the setting alone can close the remaining ~39 tok/s gap.
- All raw SSE, JSON receipts, campaign ledgers and status snapshots are adjacent. No production source changed.
