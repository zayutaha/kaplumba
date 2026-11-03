# T1 awake/idle screen

Both runs use the same T1 binary, model, prompt, 128-output request, ARC/cache,
read-ahead, staging and service-timing settings. The temporary copy of the
existing `screen.rb` harness added only the two environment variables for
service timing and spin mode. Raw before/after status, request, response, swap
and server logs are retained per run.

| Run | Spin | Outputs | Decode wall | Rate | GPU-span delta | Demand bytes | Prefetch bytes | Useful / unused prefetch | Host work sum | L1 hits | Swap used before → after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| awake | awake | 128 | 13,081.329 ms | 9.785 tok/s | 13,059.043 ms | 28,210,642,944 | 5,544,607,744 | 3,667,738,624 / 1,876,869,120 | 9,693.625 ms | 40,418 | 1,013.44 → 1,245.31 MiB |
| idle | idle | 128 | 15,693.981 ms | 8.156 tok/s | 15,669.197 ms | 28,206,874,624 | 5,552,963,584 | 3,671,506,944 / 1,881,456,640 | 9,579.570 ms | 40,418 | 1,224.75 → 2,000.69 MiB |

Runtime source counters are valid; physical-I/O counters are invalid. Both runs
had nominal thermal status and the same 4,385 slots / 9,425,928,192 B arena.
The backend allocation peak was 17,039,818,752 B, which is not OS footprint;
OS phase-footprint observations are invalid.

This pair is **inconclusive**: idle was slower while swap use increased by
about 776 MiB, and status has no correlated GPU useful-work timestamps. It
does not show that idle harms throughput or that awake's command span is
productive GPU work. The repeat awake screen was terminated before its request
completed after host free memory fell to 267 MiB. It is intentionally not
reported as a measurement. No model process remains running.
