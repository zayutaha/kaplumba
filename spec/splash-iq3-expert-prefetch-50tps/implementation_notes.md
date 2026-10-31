# Implementation notes

## 2026-10-31 - User direction and artifact metadata

- User explicitly selected IQ3_S, replacing the earlier IQ2_XS-only checkpoint restriction for this effort. User assigned shard download and specification writing to the main assistant and all implementation and testing to Gemini through `agy`.
- Hugging Face API lists IQ3_S shard 1 as 54,817,524,224 bytes, SHA-256 `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`; shard 2 as 28,800,138,432 bytes, SHA-256 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
- The published IQ2_XS and IQ3_S shard 2 entries reference the same LFS object and size. The existing Downloads file `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf` was read with `shasum -a 256` and matched `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`. The IQ3_S-named second shard in Downloads is a hard link to that identical verified content; no duplicate 28.8 GB transfer was needed. The first shard must be IQ3_S and is downloading to a `.partial` file; that transfer and its verification are not yet complete.
- Earlier IQ2_XS screen rates and simulator-based 99-100% claims do not establish IQ3_S behavior. Existing Splash worktree `/private/tmp/splash-t3b1-worktree` contains pre-existing user-owned uncommitted work; do not stage or overwrite it wholesale.
- The user requested predictive expert prefetch using DFlash proposal features and recent route history. Actual target routes remain authoritative and demand fallback is mandatory. Current target-only/verify parity and IQ3_S/DFlash compatibility remain unproven for this checkpoint.
