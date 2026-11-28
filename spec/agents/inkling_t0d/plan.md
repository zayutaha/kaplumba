# Plan

Read the existing benchmark client and README, then inspect `~/.kaplumba/dev/llama.cpp-inkling/tools/server/README.md` and route handlers. Replace the custom adapter contract with direct llama.cpp requests. Verify the request/response field names in local source before using them. For prefill, template messages with `/apply-template`, check exact count with `/tokenize`, disable prefix reuse, and request zero generated tokens from `/completion`. For decoding, reuse the same template and request the accepted sampling settings, 256 tokens, and each seed. Parse per-request `timings`; scrape aggregate `/metrics` only as a cross-check. The client never starts a server, loads weights, or edits the serving runtime.

Keep the change confined to the existing harness files and T0-D handover. Test fixture paths and bad response cases only; actual API tests belong to the coordinator's serialized model benchmark.
