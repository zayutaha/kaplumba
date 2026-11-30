# Stage timing build for the current Studio engine

Source: Splash `3becb28e7cdaa806ecf5732b88b302e7a2418034` plus
`spec/studio-pdf-128/splash-128-pages.patch` and
`spec/inkling-expert-stage-timing/evidence/stage-trace.patch`. The latter is an
opt-in host diagnostic. The source and build are in
`/private/tmp/inkling-matched-timing.Eov13e/`. Both copied Metal libraries
were SHA-256 matched against the installed engine libraries.

In the source worktree, with `probe_build` set to the absolute build directory:

```sh
make -j6 BUILD="$probe_build" PRODUCTION_AIRS= \
  -o "$probe_build/splash.metallib" -o "$probe_build/host-step.metallib" \
  "$probe_build/engine-tests/expert-store" "$probe_build/splash"
```

The build completed with engine ID
`src-7e91c874442ee3a12fff634dc7337423b0f7e48ff1c99827b1ca4a791c9772f1`
and executable SHA-256
`2d61d3c5936df45dd6622301ac51985878dce332177285ee42e98981578afd9f`.

With `SPLASH_EXPERT_STORE_TRACE_FOCUS=1`, the expert-store fixture passed.
`SPLASH_TRACE_EXPERT_ROUTE=1` produced 278 route and 342 stage records, all
accepted by `verify_stage_trace.rb on`. Unsetting the trace flag produced no
records. Deleting the first stage record from a copy caused the validator
to reject it with `route has no stage records [1, 1]`.

These are synthetic fixtures. The live Studio engine was not stopped and
no real model throughput, reads or memory were measured with the probe.
Stage timings are host intervals and need to be aligned with generation
progress before they can quantify delays.
