# Speculative decode comparison

The fixed semantic prompt, no-draft control, MTP2, MTP3 and MTP4 raw probes are under `semantic/`. Two long repeated-archive MTP2 runs are under `repeated-mtp2/`. DFlash2 artifacts are in `../dflash2/`; the no-draft control and cache medians for the repeated prompt are in `../t5-cache-screen/`.

## Results

| Mode | Workload | PP tok/s | TG tok/s | TTFT | Output check |
|---|---|---:|---:|---:|---|
| No draft, cache 0 | 56-token semantic prompt | 5.25 | 11.65 | 10.68 s | Control |
| MTP `n_max=2`, cache 0 | Same semantic prompt | 5.07 | 14.24 | 11.06 s | All 256 token IDs identical |
| MTP `n_max=3`, cache 0 | Same semantic prompt | 5.01 | 11.34 | 11.19 s | First token mismatch at generated index 10 |
| MTP `n_max=4`, cache 0 | Same semantic prompt | 4.80 | 9.36 | 11.68 s | First token mismatch at generated index 10 |
| No draft, cache 0 median | 13,825-token repeated archive | 250.27 | 15.01 | 55.05 s | Control; IDs in cache-screen evidence |
| MTP `n_max=2`, cache 0 run 1 | Same repeated archive | 214.50 | 18.70 | 64.47 s | All 256 token IDs identical |
| MTP `n_max=2`, cache 0 run 2 | Same repeated archive | 213.85 | 18.26 | 64.66 s | All 256 token IDs identical |

MTP2 is an exact-output decode-speed trade: it raised TG 22% on the semantic prompt and about 23–25% on the repeated prompt, while slightly reducing short-prompt PP and reducing long-prompt PP about 14%. Long-prompt first-token delay rose by about 17%. It does not meet the combined 90 TG / 800 PP target. It is a tested candidate profile, not a deployment recommendation for workloads that prioritize both phases.

MTP3 and MTP4 are rejected: both diverged from ordinary greedy output early and were slower than MTP2 and the no-draft semantic control. DFlash2 is also rejected: on the repeated prompt it matched output IDs but reached only 8.34 TG / 213.93 PP.

These exact-ID checks cover two prompts and do not certify arbitrary responses. No general quality claim is made from a small prompt set. Every run remained under the guarded 12 GB process-footprint cap; see the raw logs for measured peaks.
