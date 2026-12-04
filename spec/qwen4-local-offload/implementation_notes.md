# Implementation notes

- User confirmed Q4 XL, bundled n-gram, total 12 GB cap, both throughput metrics, llama.cpp first, and a separate oMLX route if it fits. No larger-memory inference run has been authorized.
- Pinned Q4 XL weights are 24,719,106,144 bytes (SHA-256 c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8); bundled IQ4_NL n-gram shard is 11,520,258,240 bytes (SHA-256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4). Both transfers use aria2 with checksum validation in ~/.kaplumba/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL. Logs: /tmp/kaplumba-qwen4-q4xl-download.log and /tmp/kaplumba-qwen4-engram-download.log.
- Built llama-server in ~/.kaplumba/dev/llama.cpp-qwen4 at 15dd330d5529f7fbb158f2b0a9e93cec5fbcf548, Metal on, release build. Source common/arg.cpp exposes mmap, lazy tensor rows, CPU experts, and the GPU expert cache.
- Published oMLX oQ4e-mtp weights are 22.4 GB with its n-gram SSD setting enabled, before KV/workspace. See https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp. Expert streaming is necessary for this checkpoint to become a candidate at 12 GB.
