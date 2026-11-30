# T5 — Source for the running Inkling engine

The engine is reproducible at the source identity level from Splash commit
`3becb28e7cdaa806ecf5732b88b302e7a2418034` and the native
`runtime/engine/Protocol.hpp` hunk in
[`splash-128-pages.patch`](../../studio-pdf-128/splash-128-pages.patch).
The other hunks modify tests and the Python wire protocol. They fall outside
the engine source digest and still belong in their respective builds.

I exported that commit from the retained Splash repository at
`/private/tmp/imt-prefill-wt` with `git archive`. In the scratch export I
applied the patch with `git apply --include=runtime/engine/Protocol.hpp`.
I read `BUILD_ID_CONSTANT_ARGS` with a Make target that prints one argument
per line and passed the constant assignments to
`dev.tools.build_identity.build_id(root, constants=...)`. The computed ID was
`src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514`,
matching T4 and the retained PDF build stamp. The archived PDF executable
at `/private/tmp/studio-pdf128.8edJ4S/build/splash` and the installed executable
both have SHA-256
`6c05e5692f2987e37b5b3236287e88400193bbeb068bb5e59d434176f14ed880`.
The export omits some development fixtures. Use a full Git worktree for tests.

The current developer tools locate `clang++`. The PDF build log and its
implementation notes show a successful native rebuild using the existing
`splash.metallib` and `host-step.metallib`, both still present in
`/private/tmp/imt-prefill-build`. This supports a host-only experiment.
The active tools cannot locate `metal` or `metallib`, so rebuilding changed
shaders still needs a Metal toolchain.

The existing `spec/inkling-expert-stage-timing/evidence/stage-runtime.patch`
passes `git apply --check` against the recovered base checkout. Its timing
data could distinguish late reads from traffic that arrives before use.
The full matched build, live timing and resident-file-page accounting remain
unverified. This audit did not build an engine or run inference.
