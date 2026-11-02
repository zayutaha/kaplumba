# Max-context memory screen (2026-11-02)

This was one direct served request on the internal AP0512Z SSD, using the
Splash binary built from `3ae6bd4` (`src-cb31a83d…`). No other model process
was running.

## Request and result

- Prompt: exactly 8,191 input tokens; generated 1 token; total context 8,192.
  The prompt was a repeated short string and its count was confirmed through the
  server tokenizer endpoint.
- HTTP 200 after 520.948 seconds; the model returned `It`.
- The live cache stayed at 4,128 slots (86 per block); L2 remained disabled.
  The memory governor declined growth: host headroom was 36,061,184 bytes after
  the request, and denied reservations increased from 3 to 7. Therefore the
  1,869-slot candidate was **not allocated or validated**.
- Engine process footprint was 15,044,300,856 bytes before the request and
  17,121,513,888 bytes after it. Its recorded process peak was
  17,971,466,248 bytes (16.75 GiB), below the 17.5 GiB process cap.
- System swap was 3,735.94 MiB before the request and 4,157.44 MiB after it
  (+421.50 MiB). It was 3,293.19 MiB before server startup, so the full run
  added about 864.25 MiB. The zero-swap acceptance condition failed.
- `/status.phase_memory.observations_valid` was false and its prefill/decode
  peak and released-byte fields were zero. This run cannot prove those phase
  measurements or that the 1,869-slot arena fits.

## Decision

The post-prefill path failed safely: the server kept the existing cache and
returned a response. This verifies a functional fallback at max context. The
max-context memory gate remains blocked; no cache growth profile is approved,
and this is not a 42 or 47 tok/s result. See the structured measurements in
[`max-context-screen.json`](max-context-screen.json).
