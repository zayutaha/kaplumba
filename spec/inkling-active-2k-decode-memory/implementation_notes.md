# Implementation notes: Inkling active 2k decode memory

- Baseline live server was idle at inspection; a 2,068-token request reported `cache_n=2048` and generated 512 tokens.
- Baseline engine `phys_footprint` peaked at 13,220,187,520 bytes (12.31 GiB); deduplicated engine + API + Studio gateways + manager peaked at 13,587,243,360 bytes (12.65 GiB). A separate short request sampled only idle and was not used as the active result.
- Existing candidate T2 estimates 1,086 MiB saved by releasing prefill scratch during decode. Its source protocol is older than the installed Python server; candidate startup failed with `protocol_fatal:unsupported_version`. Original engine SHA-256 `a824b0f6e72dcc4d5b7d4a500d741045a17b0d0eb9c4f6c80a7c153c880dee77` was restored, then Studio returned ready on build `src-3b1123a2be82affaed41c201a65867e5f5434c78a97f0ede721a77606fad428c`.
- Current source checkout is `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`, commit `47ddab6`, protocol 16. An isolated old-source T2 build's `prefill-scratch` test passed 8/8 with `MTL_SHADER_VALIDATION=1`; it is not the deployable binary due to protocol mismatch.
- The Command Line Tools selected on this machine lack `xcrun metal`. C++ candidates can be compiled and linked with the unchanged, hash-matching production metallib; any path that changes Metal sources requires a Metal compiler and is out of scope.
- Live model backend is restored and ready. No product source changes have been deployed yet.
