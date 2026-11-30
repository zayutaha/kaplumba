# Metal runtime compiler screen

The command line Metal compiler is absent. Apple's on-device Metal 4 runtime compiler compiled the 24 functions in the shipped GGUF MoE source with its local headers inlined. The scheduling variant needed the same vector width for both grid attributes. Using uint2 for both compiled successfully.

The scratch fixture uses Splash `3becb28e7cdaa806ecf5732b88b302e7a2418034`, the archived host library and shipped metallib. Its modified backend can pick the separately compiled Metal functions only through diagnostic pipeline names. Both paths run the same dispatches over the same weights, inputs and output buffers. The fixture checks the production gate/up and down kernels are present, resets scratch and poisons the output for the candidate, and compares every BF16 output byte. Forcing all column groups to zero failed the comparison at 4 rows. Restored mapping passed all five measured shapes.

| Rows | Tile | Shipped ms/layer | Scheduling variant ms/layer | Change |
| ---: | --- | ---: | ---: | ---: |
| 4 | M8 | 0.4475 | 0.4445 | −0.66% |
| 8 | M8 | 0.6230 | 0.6210 | −0.33% |
| 16 | M8 | 1.0874 | 1.0829 | −0.41% |
| 256 | M32 | 7.2184 | 7.2094 | −0.12% |
| 1024 | M32 | 20.6933 | 20.7506 | +0.28% |

These are medians of nine paired dispatches on synthetic input at shape 2304×1152, 128 experts and top 8. The runtime-compiled stock control varied from −0.44% to +0.29% versus the shipped path. The measured scheduling differences do not justify a production build for the 100 tok/s goal. Studio remained on its installed binary and model during this fixture.

Reproduce from a scratch Splash checkout at 3becb28: apply scratch-fixture.patch. Run `node inline-metal.mjs <checkout>/runtime expert-inline.metal`. Apply scheduling-inline.patch to a copy of that file. Link the two patched Objective-C++ files against the matching archived host library, e.g.:

```sh
xcrun clang++ -std=c++20 -O3 -fobjc-arc -mmacosx-version-min=26.4 -Iruntime \
  runtime/metal/MetalBackend.mm dev/benchmarks/gguf_moe_benchmark.mm <libsplash.a> \
  -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o compare
KAPLUMBA_TEST_EXPERT_SOURCE=<inline.metal> ./compare <splash.metallib> 2304x1152x128x8 9 iq3s iq4nl
```

Use the matching host-step.metallib alongside splash.metallib. For sabotage replace the two diagonal group.x assignments with `group.x = 0;` in the scratch inline source and require the specific BF16 mismatch.
