# T7a — mapped prepared-image lifecycle (2026-11-29)

Splash source commit `53e590c` implements the mapped-image path behind `SPLASH_MAPPED_WEIGHT_IMAGES=1`; existing service defaults to its anonymous buffers. Temporary backing files are unlinked immediately but held open for remap after explicit release.

The full `gguf-preparation` suite passed with zero failures using the existing T8 production metallib. Added lifecycle assertions report:

```text
mapped image load preserves exact bytes                          ok
mapped image release unmaps its bytes                            ok
mapped image restore remaps and restores exact bytes             ok
failed mapped image write releases its Metal buffer and mapping  ok
GGUF preparation tests passed (0 failures)
```

Test command:

```sh
make -j6 BUILD=/tmp/inkling-mapped-images-build PRODUCTION_AIRS= /tmp/inkling-mapped-images-build/engine-tests/gguf-preparation
/tmp/inkling-mapped-images-build/engine-tests/gguf-preparation /tmp/inkling-mapped-images-build/splash.metallib dev/tests/fixtures/weight-goldens/goldens.json dev/tests/fixtures/mlx-quantization/fixture.json
```

No model process or installed launcher was changed for this step.
