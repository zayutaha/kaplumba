# T6aa: 14 prompt threads screening run

One initial candidate screen on the same 13,815-token archive prompt. Both runs used MTP2 (`n_max=2`), eight GPU-resident MoE layers, cache off, BF16 KV, batch/ubatch 2048/1024, 16K context, 10 generation threads and 256 greedy output tokens. Only `--threads-batch` changed from 10 to 14.

| Batch threads | PP (tok/s) | TG (tok/s) | TTFT (s) | MTP accepted |
|---:|---:|---:|---:|---:|
| 10 | 216.67 | 48.09 | 63.774 | 165 |
| 14 | 205.49 | 24.42 | 67.242 | 165 |

The two 256-token ID arrays matched exactly. The candidate lost 5.2% PP and 49.2% TG, with TTFT 5.4% slower. Reject it after the screening run; a full paired sweep cannot make this a balanced improvement.

## Active memory cross-check

After the candidate request completed, `footprint -p 77158` reported 958 MB charged `phys_footprint` and 13 GB of clean mapped-file pages. `vmmap -summary 77158` reported 13.8 GB total resident, including 13.0 GB resident mapped-file pages. At the same point `top` showed 23 GB used / 100 MB unused and `vm.swapusage` showed 3,071.25 MiB in use. These figures show that the existing live guard's `ri_phys_footprint` sample does not enforce a 12 GB limit on total resident model pages. The model was stopped after this check; do not count the current guard reading alone as meeting the active-memory cap.

The `/usr/bin/time -l` wrapper was placed around `guarded-command`, not directly around `llama-server`; its 1.4 MB peak-footprint value describes the wrapper and is not a model measurement. Its 16.4 GB maximum-resident-size value is also not the same metric as charged footprint. The direct `footprint` and `vmmap` PID reports above are the accepted evidence for this screen.
