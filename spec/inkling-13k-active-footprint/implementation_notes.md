# Implementation notes: Inkling 13k active-decode footprint check

- User approved briefly stopping the live backend and explicitly confirmed an original-versus-fixed comparison. User then added attribution of the approximately 12.6 GiB resident footprint after the A/B.
- Live backend at start: API `:9321`, engine PID 79526, protocol 17, model `local/inkling-2-mini`, BF16 KV, max context 65536, expert memory 8 GiB, max memory 17 GiB, max concurrency 2. Studio gateways: `:18821`, `:18826`, `:18830`.
- Fixed native SHA-256: `4c20b1d043a474cbdb386b49fe4425fcf98b31443c502db4cf99f6b9cea2b8e3`; original native SHA-256: `a824b0f6e72dcc4d5b7d4a500d741045a17b0d0eb9c4f6c80a7c153c880dee77`.
- Prior 2k validation is documented in `spec/inkling-active-2k-decode-memory/implementation_notes.md`; it does not establish 13k behavior.
- Results and command details will be appended as each task completes.
