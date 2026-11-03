# T4 memory run 1: partial measurement

The saved run exercised prompt lengths 1,024, 2,048, 8,191 and a later 1,024
tokens. It is useful for prefill footprint and release accounting, but it does
not complete T4: every request generated one token and the engine reports
`decode.valid=false`, so no steady decode-phase footprint was captured.

`footprint-samples.log` sampled the Splash process (PID 80658) and its Python
request harness (PID 80650). The highest sampled current Splash footprint was
17,360,802,352 B (16.169 GiB); its lifetime `phys_footprint_peak` was
18,181,132,632 B (16.932 GiB). The highest concurrent sampled total across
those processes and the `time` helper was 17,789,049,720 B (16.567 GiB). Those
values are below the 17.5 GiB OS cap, but are not the missing decode measurement.

The runtime reported 1,290,518,528 B of shared-prefill release, but its
`phase_memory` record says `prefill_freed_bytes=0`, `reclaim_bytes=0`, and
`observations_valid=false`. OS samples show the process remained around
17.356–17.361 GB current footprint across the prompt phases. The expert cache
also remained at 4,385 slots / 9,425,928,192 B; `growth_allowed=false`, host
headroom was zero, and denied reservations rose from 5 to 14. The released
bytes were not converted into cache capacity. Treat this as **zero reclaim**
until a later run shows an actual footprint drop and successful cache growth.

Swap was not flat: snapshots went from 1,032.31 MiB before the run to
1,076.56 MiB after it (+44.25 MiB); the 2,048-token phase rose from 1,024.31 to
1,092.56 MiB (+68.25 MiB). There is no continuous run-scoped swap series, so
the zero-swap-growth gate is unproven and these increases cannot be attributed
to the model alone.

Raw requests, status, footprint samples and swap snapshots are in this
directory. Keep T4 open. Repeat with a multi-token decode phase, continuous
swap sampling, and observed post-prefill footprint change before claiming any
reclaim or safe arena growth.
