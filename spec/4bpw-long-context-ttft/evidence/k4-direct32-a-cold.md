# Cache-distinct K4 32x64 Direct-A result

The forced-only 32x64/4SG Direct-A clone matched raw FP32 and finalized FP16
bits at Q=28/29 across all eight projection shapes, against the staged 32x64/4SG
route. Dispatch identity was asserted. Changing the direct activation row
stride from `in_features` to `in_features + 1` made comparison fail at Q=28,
K=5376, N=2048.

Each A/B/A arm used a new packed-weight buffer and seed. The fixture shapes,
input and output sizes stayed fixed; weights were regenerated outside GPU
timestamp timing. Lower is better.

| Q | Staged baseline | Direct-A | Gain | Weighted shape A/A spread | Max shape A/A median |
|---:|---:|---:|---:|---:|---:|
| 28 | 2251.700 ms | 2153.334 ms | 4.37% | 1.95% | 2.84% |
| 29 | 2267.149 ms | 2158.950 ms | 4.77% | 1.35% | 1.97% |

Both gains are below the 5% usefulness floor. The clone and forced route were
removed. No default change or model load. After removal,
`cargo test -p kaplumba-kernels --test tile_mma_variants` passed 14 tests with
four ignored probes.
