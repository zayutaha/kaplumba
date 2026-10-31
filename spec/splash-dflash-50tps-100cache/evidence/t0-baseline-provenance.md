# T0 baseline provenance — 2026-10-31

- Original checkout: `/private/tmp/splash-t10a-slot-trace`; isolated worktree: `/private/tmp/splash-50tps-work` on branch `codex/splash-50tps-20261031`.
- Both HEAD commits: `f281612e09e00b587dc8f4693b20e4867c26c956`. Tracked binary diff SHA-256: `6f3fdc44d9a40307b46e954b0ec4263ab4fe8b6545380821488bdbaeb5a7785b`; raw diff byte-identical.
- All 13 untracked names and file contents matched by SHA-256. The original checkout remains unchanged.
- No new binary has been built from the snapshot. The binaries below are identical to each other, but their source provenance has not been proved by a rebuild:
  - `/private/tmp/splash-t10a-slot-trace/build/splash`: SHA-256 `b047e8dba07f6332a52f092d8c1fd1e81c7ef50de4fcaa64970f71fd8e0cf1ef`, 3995224 bytes.
  - `/private/tmp/splash-t10c-buffer-build/splash`: SHA-256 `b047e8dba07f6332a52f092d8c1fd1e81c7ef50de4fcaa64970f71fd8e0cf1ef`, 3995224 bytes.
- Target resolution identity: `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`; target model `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`; installed DFlash2 draft. Individual checkpoint hashes and exact runtime flags must be captured on each live run.
- Splash launcher uses an installation lock and a per-port server lock. These do not establish a common cross-runtime model lock; check for existing model processes before starting one. No model was loaded for T0.
- Working tree states were obtained with `git status --porcelain=v1`; tracked patch comparison with `git diff --binary HEAD`; untracked hashes with SHA-256. No build flags or server flags have yet been established for the observed binary.

## Copied untracked files
- `dev/tests/engine/expert_candidate_rollback_test.cpp`: `119a7854c1b55c27ec30d76b2a48ec4239bc0b67d3a6b97eeab52d6cba2e168b`
- `dev/tests/engine/selector_hidden_trace_test.mm`: `56a4acddae2f9a1aaacbbb47de5407f1412656ee1abab47232d52a1fbf8ae774`
- `dev/tools/analyze_expert_saliency.rb`: `f2d2305940f1fcbc49164367ae224f763163295ce48977b041025bf9d892ddee`
- `dev/tools/analyze_history_coverage.rb`: `4465411fefae7da4ddb90be53f9f424094d80fa28bf6da136c87f82841d6d32c`
- `dev/tools/analyze_temporal_recurrence.rb`: `46b9da9139bc4bf3776875ff735953338f390b600f59f91f78e698fa75a32278`
- `dev/tools/analyze_window_working_set.rb`: `1d4987580a93e6a2a0b589f1e11a25725f256cff33ca44ad10dae9a558d3a160`
- `dev/tools/expert_predictor_t10c2.rb`: `c939304359347154886b1d80bc2985d8b83470f5ddaeff19bc6ceef2536b5646`
- `dev/tools/test_bounded_lookahead.rb`: `330bdd8c396bebd5570d50a38365f561bf3f1f178643ad8fa95f7f4a6b06257e`
- `dev/tools/test_lookahead_prefetch_cache.rb`: `613be5f57b655dbe905d4cfd6aa09c694ff6702b2ffb7b999fd7c55486c4c626`
- `dev/tools/test_prefill_warm_cache.rb`: `8d6bdaa07b1cf8746d1733b5d316c43dca276f548ac2cbcf98169bc5df75b85a`
- `runtime/model/CandidateReservationRollback.hpp`: `3d4f048b83f1dac2805ba0ae057461b7fd710f754cb1a2cf19a9ed149a2375f6`
- `runtime/model/GgufQuantIdentity.hpp`: `57aae6dbfaa90398312c1dfc6019335fdc2ea1a1594b5fcd3cb57a445c8b3611`
- `runtime/model/SelectorHiddenTrace.hpp`: `2571819ec1c659021f21bb62ba3cb3aa1bb12e3f577279f35533a6d45b47cf76`
