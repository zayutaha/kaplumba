# Implementation notes

## 2026-10-31 - User direction and artifact metadata

- User explicitly selected IQ3_S, replacing the earlier IQ2_XS-only checkpoint restriction for this effort. User assigned shard download and specification writing to the main assistant and all implementation and testing to Gemini through `agy`.
- Hugging Face API lists IQ3_S shard 1 as 54,817,524,224 bytes, SHA-256 `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`; shard 2 as 28,800,138,432 bytes, SHA-256 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
- The published IQ2_XS and IQ3_S shard 2 entries reference the same LFS object and size. The existing Downloads file `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf` was read with `shasum -a 256` and matched `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`. The IQ3_S-named second shard in Downloads is a hard link to that identical verified content; no duplicate 28.8 GB transfer was needed. The first shard must be IQ3_S and is downloading to a `.partial` file; that transfer and its verification are not yet complete.
- Hugging Face's model card identifies this as a mixed-format, non-uniform 3.50 bpw checkpoint: IQ3_S names the release, not necessarily every tensor's GGUF type. It states shard 2 is the shared n-gram table; shard 1 is 54.8 GB and both shards total 83.6 GB. The card's whole-shard residency guidance describes its own intended setup, not a proof that Splash's streaming design can or cannot work under our memory cap. Source: `https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/README.md`.
- Source inspection found IQ3_S format definitions, embedding/repack and linear kernels in the current dirty Splash worktree (`runtime/model/GgufFile.hpp`, `runtime/metal/abi/QuantFormat.h`, `runtime/metal/kernels/common/quant_formats.h`), but this does not establish that every format or this complete mixed checkpoint loads or runs correctly.
- Earlier IQ2_XS screen rates and simulator-based 99-100% claims do not establish IQ3_S behavior. Existing Splash worktree `/private/tmp/splash-t3b1-worktree` contains pre-existing user-owned uncommitted work; do not stage or overwrite it wholesale.
- The user requested predictive expert prefetch using DFlash proposal features and recent route history. Actual target routes remain authoritative and demand fallback is mandatory. Current target-only/verify parity and IQ3_S/DFlash compatibility remain unproven for this checkpoint.

## 2026-11-01 - T0 Artifact verification and split layout

- Both IQ3_S shards verified by exact byte size and SHA-256 against Hugging Face metadata:
  - Shard 1: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
    - Bytes: 54,817,524,224
    - SHA-256: `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
  - Shard 2: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
    - Bytes: 28,800,138,432
    - Hard-linked to verified existing ngram shard `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`
    - SHA-256: `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`
- Created target split directory `/private/tmp/kaplumba-splash-ggufs/iq3/` containing symlinks to both shards.
- Built clean Python 3.12 `.venv` in `/private/tmp/splash-t3b1-worktree` with pinned `requirements.txt` (including `tokenizers==0.22.2`, `transformers==5.15.1`).
- Linked engine build directory (`/private/tmp/splash-t3b1-build` -> `/private/tmp/splash-t3b1-worktree/build`).
- Executed native `install.local.prepare_local_model` for the IQ3_S target with the installed DFlash2 draft (`/Users/zayaantaha/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2`).
  - Passed `model-check gguf none|gguf` compatibility inspection.
  - Derived metadata hash: `03f17ed58a17392440c610825ea3f6ece1cb0a78f5f82152417c19a56b47a2f3`.
  - Constructed immutable resolved model layout at:
    `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - Resolved `model.json` SHA-256: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.

