# T1d — Read-only Splash cache audit

## Finding

The `cache=0` display is a zero reusable model-state boundary, not proof that Splash found no matching token KV blocks. Splash matches exact 32-token blocks using the parent block, token IDs, image identity, and request cache salt. It reports only the deepest block with a reusable composite model state as `matched_prompt_tokens`. Thus a prompt can share many token IDs yet report zero when no matching block/state is available at request admission. Source: `~/.kaplumba/bin/stack-s93/root/runtime/engine/Cache.cpp:227-254,283-318`; `Cache.hpp:27-48`; `Engine.cpp:1195-1207`.

The observed unchanged-settings follow-up (2,432/2,572) is consistent with 76 reusable 32-token blocks. The Search/Tools case has 2,448 equal leading IDs, which is enough for 76 equal full blocks (2,432 tokens), but does not establish that their state survived, that both requests had the same effective cache identity, or that the comparison used the exact token vectors admitted by the engine.

## Request-field comparison

| Field | Unchanged follow-up | Search/Tools changed | What source confirms |
|---|---|---|---|
| `messages` | Prior Studio history plus newest user message | Same construction, plus disabled-group system policy inserted immediately before newest user | `studio.html:841-868`; Search/Tools policy differs by setting. Earlier shared history remains earlier in the message list. |
| `tools` | `toolSchemas()` | Same `toolSchemas()` | Schemas are built without consulting Search/Tools state (`studio.html:810-815,871-879`). |
| `tool_choice` | Included as `none` only on the last tool-loop round | Same condition | `studio.html:899-901`; a change in loop-round number/order could change it, but this is not directly caused by a toggle in the shown builder. |
| `cache_salt` | `inkling-studio-system-prefix-v1` | Same constant | `studio.html:871-872`; server hashes it to 128 bits (`frontend.py:604-617`). |
| Thinking/template fields | `chat_template_kwargs.enable_thinking`, plus conditional `reasoning_effort` | Same if Thinking unchanged | `studio.html:875-877`. Excluded as the explanation for the stated Search/Tools comparison. |
| Sampling/output/progress | Current `FIELDS`; `return_progress=true` | Same construction | These affect generation/progress, not the cache identity in `EngineRequest` (`Types.hpp:61-85`). |

The server renders the request's messages and tools into template tokens (`frontend.py:884-940,922-940`), and token blocks are cached under exact tokens plus image spans and salt (`Cache.hpp:27-32,96-101`; `KvCache.cpp:55-68`). Tool schemas also select the chat template (`frontend.py:925-939`). Although Studio source keeps its schema array stable, source alone cannot prove that the two live requests had byte-identical schemas, rendered messages, selected template, token vector, images, or cache salt after gateway normalization.

## Cache fields and user-visible mapping

- **`matched_prompt_tokens`**: protocol StartEvent's cached prefix length (`server/protocol.py:327-333`). Backend sets it from Splash's `resumeBoundary` (`runtime/engine/Engine.cpp:1195-1200`), which is the deepest available state boundary, not `kvBoundary` (`Cache.hpp:34-48`). Backend maps zero/nonzero to `cache.status=miss/hit` and forwards the same value as matched tokens (`server/backend.py:860-872`). The usage API exposes it as cached tokens (`server/api_shapes.py:1000-1015`). This is what the UI's `cache=0` reflects.
- **`prefix_tokens`**: no field with this name was found in the installed Studio server or engine source. Studio's displayed `cache` value is instead driven by progress metadata: it computes new tokens as `total-cache` (`studio.html:897-898`), where server progress `cache` is `job.cache.matched_tokens` (`server/backend.py:885-895`). Do not treat an external `prefix_tokens` value as equivalent without identifying its producer.
- **`state_source`**: no field with this name was found in the installed source. The cache can acquire the deepest in-memory or disk-restored composite state; disk state is separately counted (`Cache.cpp:295-307,321-328`). No per-request source label is exposed in the cited path.
- **`lost_state`**: internal `CacheLookup.lostState`, set only when matched deeper KV had previously held a state that is now absent (`Cache.cpp:310-318`). It increments aggregate `lost_state_misses` (`Cache.cpp:321-328`, status serialization `runtime/engine/Status.cpp:614`). It is not the `cache=0` field and is not directly returned in the request result. If KV blocks match but no reusable state exists for another reason, `matched_prompt_tokens` can still be zero without incrementing `lost_state_misses`.

`Cache::lookup` keeps separate `kvBoundary` and `resumeBoundary`: it finds matching token blocks, then acquires a reusable state. The request starts from the latter. `extendMatch` stops at the first missing full block and deliberately leaves one prompt token unshared (`Cache.cpp:227-254`). Engine request starts and cache-hit counters use the state resume boundary (`Engine.cpp:1195-1207`). Therefore, 2,448 common token IDs and `cache=0` are not contradictory on their own.

## Plausible causes ranked by evidence

1. **Usable state was unavailable at request admission (strongly supported by cache semantics).** A token/KV match can exist while the reusable state boundary is zero; the reporting path intentionally exposes the state boundary. `lost_state_misses` can distinguish one specific lost-state case, but zero does not rule out a missing/deeper state or no matching state. This is the narrowest explanation consistent with source and the reported long common prefix.
2. **The 2,448-token comparison is not the exact engine prompt identity (plausible, unproven).** It may compare rendered text/token IDs from a probe rather than the normalized request after tool/template processing. Cache lookup includes actual prompt token blocks, image-span identity, and salt. Stable salt alone does not guarantee a key match. Inspect captured request and admitted token vectors before attributing this to eviction/state loss.
3. **Request ordering or intervening cache use changed what remained reusable (plausible, no direct evidence in this audit).** Requests are serialized/admitted by Splash's scheduler and cached states are independently managed. A changed-setting toggle itself sends no request per T1c; however another intervening generation, pressure/eviction, or tool-loop round could alter which state is available. No port was queried, so this cannot be confirmed here.
4. **Search/Tools schema mutation or cross-chat identity is less supported by the inspected Studio builder.** `toolSchemas()` is setting-independent and the fixed salt does not include chat identity. Server template selection depends on normalized tools, but no code path found here keys by session/chat ID. Cross-chat reuse is therefore allowed for identical prompt blocks and salt; conversation tokens remain part of the exact block chain, preserving isolation. The request capture is still needed to rule out schema/order differences.

Thinking/effort is not used to explain this result. The server passes template effort options through template rendering (`chat_templates.py:102-129`), so effort can change earlier token IDs; the supplied evidence explicitly excludes that case.

## Safe next step

Make one read-only request capture on the next already-authorized live verification, with no extra toggle request or model process: record the two exact outgoing JSON bodies, rendered/admitted token IDs, selected template identity, image spans, salt digest, request order, and the cache status fields. At the same time capture the before/after deltas for `kv_hit_tokens`, `lost_state_misses`, state evictions, and state disk hits from the existing status interface. Compare the state-resume boundary with the token LCP rounded down to 32; do not infer from `prefix_tokens` or a stable salt alone.

Interpretation:

```text
same first 2,432 tokens + KV hit + lost_state_misses rises  -> state was lost
same first 2,432 tokens + KV hit + lost_state_misses flat   -> inspect state availability/restore boundary
same first 2,432 tokens only in external probe             -> capture/normalization mismatch remains likely
first exact block differs or salt/images differ             -> request identity mismatch
```

Only if the capture proves that identical blocks and salt are present but the deepest reusable state is lost should the next implementation task target state retention/recovery. If it proves token or identity divergence, fix only the Studio message/request construction causing that divergence. Preserve the existing salt boundary and exact-token matching; do not weaken chat isolation or alter model semantics.

## Safety and scope

Read-only source inspection only. No localhost requests, ports 9321/18821, model loads, GPU work, benchmarks, service configuration changes, source edits, or commits were performed.
