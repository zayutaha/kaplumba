# T7b — whole-service mapped-image candidate rejected (2026-11-29)

## Candidate ready measurement

Candidate used source commit `53e590c`, build ID `src-bea96d42c6743002b59144e51dbf162251da4c2026d62b91ad704c1424e7cbd9`, model SHA `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`, same loaded layout `7c5b89bd0dc9bdab18863b12be93614562ad72a0d8e0a3c43191eaa4622538a3`, and exact BF16 KV/no quantization. Active KV was zero.

| Process | Current `phys_footprint` |
|---|---:|
| Native engine | 5,127,458,200 B |
| API | 478,923,248 B |
| Studio gateway | 15,483,384 B |
| **Sum** | **5,621,864,832 B (5.62 GB)** |

The apparent process-footprint win did not reduce whole-host pressure: `top` showed 23 GiB used and only 477 MiB unused, with 11 GiB wired; swap had 1,745.62 MiB in use. `memory_pressure -Q` reported 42% free. Host admission held back 5,124,177,920 bytes, leaving the expert floor at 3,465,606,672 bytes (2.97 GB arena + 0.493 GB staging), 1,024 slots and 970 resident experts. Normal service used the full 8.59 GB cap/floor and had about 1,484 resident experts at ready.

## Studio smoke and gate

One seeded streaming request through gateway port 18821 returned 96 completion tokens but no visible answer content before the limit. Whole-request throughput was approximately 11 tokens/s. The smoke harness did not observe a first visible token, so its reported TTFT was invalid; no TTFT or decode-only claim is made. This failed the visible-output/performance screen, so the full response matrix was stopped. No exact sampled-text parity claim is made.

## Restore

Stopped the opt-in candidate and restarted the original installed `./engine/splash` without `SPLASH_MAPPED_WEIGHT_IMAGES`. `/status` is ready with original build ID `src-163c9bca4d17094794180281152d73fe59e70c03ab29dcd2319e54713db81ce4`, unchanged model SHA, exact BF16 KV, zero active KV, and all eight expert chunks. Studio returned HTTP 200. The mapped path is rejected for serving in its current form; its process-footprint result was page-cache accounting, not a total-memory and speed win.
