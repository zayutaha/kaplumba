# Implementation notes

- 2026-11-29: User confirmed scope is appending a new image to the newest turn; replacing an older image is excluded because following context changes. Exact KV and answer quality must be preserved.
- Existing Studio browser code stores image data URLs in the user message and serializes the full message array in `requestMessages()`. Server tokenization cache previously showed 8,929 reused text tokens, but native `reused_tokens` was zero. These are distinct metrics.
- Read-only `/status` on port 9321 currently reports `kv_hit_tokens=9568`, `reused_tokens=0`, `state_captures=5`, `capture_cuts=3`, `junction_materialization_failures=3`, plus 8,929 tokenizer-cache reused tokens. This is aggregate recent service data, not an isolated image request; it suggests native state retention/capture rather than dropped browser history but does not prove the image is the cause.
- Prior cache investigations (`spec/inkling-prefix-state-diagnosis`, `spec/inkling-prefix-shared-descendant-retention`) found intermittent state loss and capture cuts under memory pressure. T1 must isolate the image sequence before policy changes.
