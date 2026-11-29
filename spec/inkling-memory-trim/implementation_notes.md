# Notes
- 2026-11-29 measured: engine charged 14.39 GB (fixed 5.02, kv 0.73, states 0.05, experts 8.59); footprint 13 GB. GGUF tensors: experts 9.52 GB, token_embd 0.93, output 0.32, attention ~0.5, rest ~0.2 (non-expert ~1.9 GB). "fixed 5.0" = 1.9 weights + vision 0.64 + draft 0.43 + prefill scratch 1.15 + reserves 0.8 + decode 0.09.
- Prefill scratch rows = compile-time SPLASH_PREFILL_TOKEN_BUDGET (model/Model.hpp:671): shrinking it likely slows prefill; investigate release-when-idle instead.
- Build: `make BUILD=/tmp/<dir> PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' all` (spec/inkling-studio-head-cache/evidence/t7/build.txt); copy the exact installed metallibs, only the splash binary changes.
