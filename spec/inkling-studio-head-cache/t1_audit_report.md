# T1 audit: Studio shared head and bounded state cache

## Scope and result

This is a source-only audit. No server, model, Studio request, build, or test was run. The Luna audit worktree did not contain the Studio body evidence. The coordinator then checked the referenced evidence in the main repository at `spec/inkling-studio-options-visuals/evidence/t1e-20261129/` and appended the exact comparison below. No evidence was missing from the repository; only its isolated worker worktree lacked it.

## Facts from served source

### Frontend head boundary

`server/frontend.py::_head_tokens` (lines 99–126) returns zero unless the first message is system or tools are present (109–111). It scans the already-rendered token IDs for the earliest exact `ChatFormat.turn_openings` sequence and returns its token index (112–126). Thus the head is a rendered-token boundary, before the first non-system/tool-rendered turn, not a text or message-count heuristic. `render()` calls it with the rendered `tokens`, prompt messages/tools, and format openings (790–801); `RenderedPrompt.head_tokens` is carried into the engine request as `head_tokens` (server/frontend.py:138–139, 933).

The frontend docstring says system content is text and images are in user/tool turns, so the head contains no image (server/frontend.py:107–108). This is a source invariant, not a comparison of the missing saved bodies.

### Engine boundary and state capture

The engine rounds the supplied head count down to a whole KV page in `Engine::headBoundary` (runtime/engine/Engine.cpp:884–886). `keepsCheckpoint` marks a non-disposable state at either that rounded head boundary or the prompt replay boundary as one that preserves the prior checkpoint (888–891).

`configureDraftStatePlan` adds disposable progress checkpoints, optional junctions, the head boundary, the latest replay boundary, and the prompt replay boundary in that order, subject to minimum-gain and boundary checks (Engine.cpp:1281–1308). The head is an ordinary complete state; source comments explicitly intend it to serve the next conversation sharing the head (1297–1301).

During prefill preparation, `Engine::reserveCaptures` walks planned boundaries in ascending order (runtime/engine/EngineMemory.cpp:689–706, 742–753). For a kept boundary preceded by a disposable checkpoint, it attempts a separate state reservation under a `SettledOnce` claim. If this reservation fails it rewrites the previous capture's token boundary, effectively taking that checkpoint's buffers instead; it does not retry indefinitely (709–740). Otherwise it uses `reserveCapture` (732–740). Publication occurs after prefill reaches the boundary in `publishReachedStateBoundaries`, then `publishStateBoundary` selects/reuses or publishes the composite state (runtime/engine/Engine.cpp:1409–1450, 1464–1574).

At publication, an ordinary replay/head state can keep the previous rolling checkpoint; when it cannot reserve its own buffers, `fromLane` permits taking the completed state from the lane. If needed, the resident prior checkpoint can be retired once before snapshot retry (Engine.cpp:1508–1534). Head publication is reported to write-behind with the head flag (1568–1573).

### Exact cache identity and reclaim path

`Engine::sharedPrefillBoundary` immediately returns zero when cache salts differ; otherwise it compares exact prompt token IDs, floors the common prefix to whole pages and clips to both replay boundaries. It also compares image spans that start below the candidate boundary and clips to the first unequal image span (Engine.cpp:893–923). This is the source path that prevents a shared state across salt/token/image mismatch. The saved body evidence is needed to establish that the four Studio requests actually enter this path with matching salt and exact common head tokens.

`StateCache::resumePoint` protects the newest ordinary state, falling back to the newest checkpoint only if no ordinary state exists (runtime/engine/StateCache.cpp:274–284). `Cache::keptStates` passes that resume point into a reclaim walk (runtime/engine/Cache.cpp:958–966). The walk visits checkpoints, then ordinary states, then in-use states (Cache.cpp:797–811, 826–838); when recycling specifically for states, the comment confirms oldest checkpoint then oldest ordinary, with in-use after others (Cache.cpp:1596–1607). Pins exclude candidates from reclaim (`StateCache.cpp:370–400`) and reclaim skips a state with a pending write or accounts for disk/offload transitions (370–395).

### Likely source-level explanation for the trace (hypothesis)

The likely mechanism is class/order protection, not a token-boundary mismatch: the head is published as an ordinary state, while the newer option-specific conversation resume state is also ordinary and becomes the newest ordinary `resumePoint`. Reclaim keeps that point (StateCache.cpp:274–284; Cache.cpp:958–966) while walking oldest ordinary candidates, so an older head state can be selected before the newer option-specific state. If state-buffer reservation is constrained, capture admission can also fall back to the preceding checkpoint/lane state, and a failed capture/publication leaves no reusable head publication. These source paths are consistent with the plan's trace summary, but the referenced live trace artifacts are also absent from this worktree, so this explanation is a hypothesis, not a verified reconstruction of that trace.

## Exact token/salt relationships

| Evidence requested | T1 result |
|---|---|
| Four saved body identities and option variants | Present; request bodies indexed 0–3 |
| Cache salt equality across the four bodies | All equal: `inkling-studio-system-prefix-v1` |
| Exact common rendered token prefix | Pairwise LCP: 0/1=2948, 0/2=2948, 0/3=2936, 1/2=2953, 1/3=2936, 2/3=2936 tokens |
| First option-policy difference is strictly after reusable page boundary | Yes: common exact prefix is 2936 tokens; engine rounds cache boundary down to whole pages (the live trace reports 2912), leaving 24 tokens before the first difference |
| Thinking option | `enable_thinking` is false in requests 0–2 and true in request 3; the rendered-token LCP with request 3 is 2936 |
| Search/tool option | The four request bodies retain the same cache salt and 9 tool definitions; the varied conversation/message suffixes begin after the common prefix |
| Images within shared head | No body image is in the stable system/tools head; frontend source says images are in user/tool turns, and engine clips reuse at the first unequal image span |

The exact LCPs were computed from the ordered `prompt_tokens` arrays in `rendered-token-arrays.json`, comparing integer IDs pairwise. The common prefix across all four is therefore 2936 tokens. Engine `headBoundary` floors `head_tokens` to `KvCache::pageTokens`; prior live trace reports the selected shared boundary as 2912 tokens, which is safely within that exact common prefix. This establishes the input identity gate for T2. No token arrays or request bodies were modified.

The common salt and token-prefix conditions pass. The saved artifacts do not include the serialized numeric `head_tokens`, tokenizer identity, or explicit image-span table, so T2 must continue to assert the existing engine's exact cache salt/token/image checks; no relaxed identity condition is allowed. The source establishes that the rounded shared head is at most 2912 tokens and the exact common prefix is 2936.

## T2 non-model fixture design

Use real engine/cache test fixtures with synthetic, deterministic state objects and a fake model/state allocator; do not load weights, start a server, or invoke a model. Use a tiny configured page size if test helpers support it; otherwise express token positions as multiples of `KvCache::pageTokens`.

1. Construct a request with a shared exact token sequence `[head][variant suffix][conversation tail]`, nonzero equal salt, no image spans in the head, and `head_tokens` ending at a page-aligned boundary. Configure state boundaries so an earlier disposable checkpoint precedes head, then head, then a newer option-specific replay state.
2. Publish distinctive synthetic composite-state markers at those boundaries through the real `Engine`/`Cache` publication path. Assert exact block/token boundary, checkpoint/ordinary class, and that published head state is reused by a second request whose tokens/salt match through head but whose suffix differs.
3. Constrain the existing state-buffer reservation to permit the head reservation only after choosing/reclaiming the newer option-specific state. Assert capture stays at the head boundary, head publication succeeds, the newer option-specific state is the reclaimed victim, and a subsequent variant resumes at head and replays only the suffix. Assert cache entry and byte counts never exceed configured caps; no new slot/buffer is introduced.
4. Separately exercise a request without a shared head and assert existing prompt replay-point selection remains unchanged. Include a second request with one changed head token, one with changed salt, and one with a changed image identity/span starting below the candidate boundary; each must have zero shared-head reuse.
5. Pin/actively use the newer state and repeat pressure: it must remain protected and the existing fallback must report capture/publication refusal or use the existing lane/checkpoint path without blocking or retry loops. Add cancellation/failure before and after capture and assert no partial/stale head publication.
6. Make the eviction assertion name both candidate boundaries and expected victim (e.g. `head boundary retained; option-specific resume boundary evicted`). This gives T3 a precise sabotage target: invert/remove head preference and prove this cache-boundary assertion fails, then restore it.

This design tests exact identity and resource policy at source level with controlled state markers. T2 still needs the saved Studio body audit as its fixture input/acceptance precondition; synthetic variants alone cannot establish that Studio's actual prompt places all option differences after the common head.
