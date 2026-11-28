# Plan

Create a small standalone harness under the parent spec's `bench/` directory. Use the installed runtime's HTTP interface and the existing Studio/server launch path only as a client. The coordinator supplies the already-running server endpoint; this worker never starts a model. Tokenize prompts through that endpoint before generation and reject cases that do not match the requested length. Emit JSON Lines with prompt label, seed, exact input count, completion count, prefill timing, TTFT, decode tok/s, and the OS footprint supplied by the outer measurement command. Include a fixture or dry-run for parser and argument tests.

Before code, inspect the existing server metrics and benchmark tools. Avoid reimplementing model sampling or altering server settings. Do not count model-load time as prefill. Use fresh prefixes for prefill lengths and test warm multi-turn prefix reuse separately.
