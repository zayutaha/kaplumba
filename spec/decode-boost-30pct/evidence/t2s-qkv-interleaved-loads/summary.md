# T2s: alternate activation and packed-weight reads

- Production entry: `linear_gemv_ishizuki_k3_fused3_sk2`
- Shape: K=5,376; Q/K/V widths=8,192/4,096/4,096; split-K=2
- Comparator: per tile, load its four activation scalars and its packed quad words before the original extraction/FMA blocks.
- Correctness: exact raw FP32 output and full finite coverage on four rotating packed fixtures. Fail-first tile-2 load redirected to tile 3 and detected.
- Exploratory timing: 10 rounds won 10/10 (+0.89 GB/s median) but A/A max was 4.22 GB/s.
- Extended timing: 20 rounds won 12/20; median paired delta -0.005 GB/s; median absolute A/A difference 1.711 GB/s; max 3.009 GB/s.
- Decision: reject. No production change, model decode, or inherited baseline rerun.
- Raw timing: `streaming.txt`, `streaming-20.txt`.
