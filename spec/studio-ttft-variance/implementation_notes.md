# Implementation notes: studio-ttft-variance

Measured 2026-12-05 on the live Studio stack (Splash 127.0.0.1:9321, gateway 127.0.0.1:18821, model local/inkling-2-mini, Inkling 2 tower, 65536 context). Every live request ran under the shared lock `~/.kaplumba/jobs/studio-live.lock` (`run_locked.sh`, `run_locked_py.sh`). Another agent's `suite.mjs` held the lock for stretches; my wrappers waited. Nothing was started, stopped or restarted. No file outside this folder was edited.

Definitions (per the 2026-12-05 clarification): **TTFT = time to the first delta of any kind** (reasoning or content or tool call), `ttft_any = min(first_reasoning_ms, first_visible_ms)`. Hidden reasoning is not ranked as a cause. Prefill tok/s = Splash `splash_prefill_input_tokens_total` / `splash_prefill_wall_milliseconds_total` over the request. Gateway overhead = tiny request via 18821 vs 9321.

## Files
- `harness.py`: Studio-shaped request builder and streaming client. `check` prints the hashes of the reconstructed prompt. Batches `first_turn`, `followup`, `switch`, `tool_round`, `thinking_toggle`, `image`, `effort_change`, `date_change`, `gateway_overhead`, `purge_switch`.
- `run_locked.sh BATCH`, `run_locked_py.sh SCRIPT ARGS`: shared-lock wrappers (`shlock`, retry 60x20 s, `alarm 118`).
- `run_all.sh` (R1), `run_phase3.sh` (R7, R5), `run_r3.sh` (R3 paired).
- `extra.py` (R5 `lan`; earlier R6 `image`), `extra2.py` (R7 `prefill`, `imgchat`, `imgres`).
- `cpu_prepare.py`: CPU-only timing of Splash's own `prepare_inkling`, run with `~/.kaplumba/splash-runtime/.venv/bin/python`. No model, no lock.
- `analyze_r1.py`, `analyze_r7.py`: tables from `data/*.jsonl`.
- Data: `data/samples.jsonl` (R1 and R3, 39 records), `data/r7.jsonl` (R7), `data/extra.jsonl` (R5), `data/cpu_prepare.jsonl`, `data/r1_table.txt`, logs `data/*.log`.
- Image copies for resolution tests are in the scratchpad (`.../scratchpad/imgs/`), not in the repo. Source photos are `~/Downloads/IMG_8663.JPG` (4032x3024, 2.23 MB). They are personal photos, so only sizes and hashes are recorded here.

## Prompt reconstruction (verified)
`harness.py check` prints `sys_sha 0853d976`, `policy_sha 8565be49`, `tools_sha d768a5f0`. These match the gateway trace lines in `~/.kaplumba/bin/studio-model-manager-gateway.log` exactly (hash of `{"content","role"}` with sorted keys). So the system prompt, per-turn policy message and tool schemas are byte-identical to what Studio sends today. Tool schemas come from `GET /studio/tools` with the find_urls transform (studio.html:1471-1482).

Studio body fields used: `cache_salt` (studio.html:1655), `chat_template_kwargs.enable_thinking: true` and `reasoning_effort` (1663-1668), sampler values from the Thinking preset (studio-assets/models.json), `stream_options.include_usage`, and `max_tokens` lowered from 32768 to 384 or 1 for speed. Lowering max_tokens does not change prefill.

## Raw samples: R1 (ttft_any, ms)
Full table: `data/r1_table.txt`. Median and range per scenario (n=3 unless noted):

| scenario | ttft_any ms, median (range) | prompt tokens | cached | new tokens |
|---|---|---|---|---|
| (a) first turn of new chat, warm system prefix | 250 (240..4894) | 2766-2771 | 2752 | 18-19 |
| (a') first turn, cold system prefix (`first_turn-0`) | 4894 | 2766 | 0 | 2766 |
| (b) follow-up same chat | 493 (379..529) | 3137-3200 | 3072-3136 | 45-64 |
| (c) switch back to chat X (no purge) | 607 (564..1401) | 3137-3196 | 2752-3136 | 60-419 |
| (c) switch back after Studio purge (paired) | 1196 (1087..1242) | 3150-3200 | 2752 | 398-448 |
| (d) turn after tool round, round 2 (3 samples) | 210 / 233 / 191 | 2872-2999 | 2848-2976 | 23-40 |
| (d') tool round 1 (cold system prefix in sample 0; warm in 1-2) | 4789 / 283 / 287 | 2781 | 0 / 2752 / 2752 | 29 |
| (e) Thinking on (5 records) | 289 / 237 / 199 / 215 / 186 | 2765 | 2752 | 13 |
| (e) Thinking off, Instant preset body (4 records) | 202 / 184 / 169 / 222 | 2765 | 2752 | 13 |
Thinking off still reasons: 463-1787 reasoning characters before the reply, the same order as Thinking on (404-1834).
| (f) image turn (64x64 synthetic PNG, R1) | 325 (240..469) | 2772 | 2752 | 20 |

Note on (e): the Thinking-off preset (`instant`) sends the same body as Thinking on. `enable_thinking` is always true (studio.html:1664-1665) and `reasoning_effort` comes from the profile (`effortNow()`, 1666), not from `S.think`. `S.think` only controls display (2077). So "Instant" still reasons at effort `high`. Reasoning is excluded from the causes per the clarification.

Gateway overhead (`gateway_overhead` batches, 3 pairs): tiny request via 18821 vs direct 9321, `ttft_any` 136-286 ms and 172-250 ms respectively, same prefill. The difference is within noise (<15 ms first byte, no measurable overhead). The gateway is not a TTFT cause.

## R7: long prompts (max_tokens 1, `data/r7.jsonl`)
The Studio system prefix alone is 2752 tokens, so the payload sizes are offset. `target` is nominal user text; the real payload is `prompt_tokens - 2752`.

| target | mode | prompt tokens | cached | new tokens | Splash prefill ms | prefill tok/s | done ms (TTFT proxy) |
|---|---|---|---|---|---|---|---|
| 1k (payload ~1.3k) | cold | 4021 | 0 | 4021 | 6525 | 616 | 6809 |
| 1k | cold | 4027 | 2752 | 1275 | 2167 | 588 | 2208 |
| 1k | cold | 4028 | 2752 | 1276 | 2178 | 586 | 2219 |
| 1k | warm | 4021-4028 | 4000 | 21-28 | 191-248 | (small n) | 203-285 |
| 4k (payload ~5k) | cold | 7725 | 2752 | 4973 | 8286 | 600 | 8508 |
| 4k | cold | 7714 | 2752 | 4962 | 8290 | 599 | 8367 |
| 4k | warm | 7714-7725 | 7712 | 2-13 | 51-122 | (small n) | 91-169 |
| 8k (payload ~10k) | cold | 12643 | 2752 | 9891 | 16816 | 588 | 16992 |
| 8k | cold | 12637 | 2752 | 9885 | 16776 | 589 | 16912 |
| 8k | warm | 12637-12643 | 12608-12640 | 3-29 | 79-159 | (small n) | 99-171 |
| 16k (payload ~20k) | cold | 22487 | 2752 | 19735 | 34852 | 566 | 35138 |
| 16k | warm | 22487 | 22464 | 23 | 128 | (small n) | 156 |
| 32k (payload ~40k) | cold | 42708 | 2752 | 39956 | 76690 | 521 | 77244 |
| 32k | warm | 42708 | 42688 | 20 | 145 | (small n) | 175 |

Attribution: a warm prefix makes TTFT almost independent of length (~100-175 ms). A cold payload costs ~0.6k tok/s at 1-8k, falling to 521 tok/s at 40k (attention cost grows with length). At 32k a cold request takes 77 s; a warm repeat takes 0.18 s. Cached counts are multiples of 16 tokens (2752, 4000, 7712, 12640, 22464, 42688), consistent with block-granular prefix reuse. Cold runs here keep the system prefix cached (2752), so they measure the payload miss only. The first cold run at 1k had cached 0, which is the cold-system-prefix case.

Single-sample caveat: 16k and 32k have n=1 cold and n=1 warm. The 32k request came in under the 118 s alarm.

## R7: image first turn and follow-ups (IMG_8663, full size, `data/r7.jsonl`)
Image tokens: 4073 (prompt 6812 minus text-only 2739; the engine's own count is 4070). Body size 2.98 MB base64 per request.

| step | prompt tokens | cached | new tokens | image encodes (delta) | embedding reuses (delta) | Splash prefill ms | ttft_any ms |
|---|---|---|---|---|---|---|---|
| warm-up (non-stream, max 8, Studio prefillMedia shape) | 6850 | 0 | 6850 | 1 | 0 | 17147 | (n/a, Send waits for it) |
| turn 1 (image first turn) | 6886 | 6848 | 38 | 0 | 0 | 367 | 492 |
| turn 2 (follow-up) | 7020 | 6976 | 44 | 0 | 0 | 354 | 471 |
| turn 3 (follow-up) | 7158 | 7104 | 54 | 0 | 0 | 344 | 465 |
| turn 4 (follow-up) | 7295 | 7232 | 63 | 0 | 0 | 340 | 479 |

Evidence for (c), answering "is the image re-encoded or re-prefilled each turn": **no**. Across turns 1-4 the encoder counter does not move (0 encodes), and the cache covers all 6848-7232 earlier tokens including the 4073 image tokens. Each follow-up prefills only its new 38-63 tokens (about 0.35 s). The image is re-sent in the body (2.98 MB each turn, `body_bytes` 2.98-2.99 MB), so the wire cost recurs even though the compute does not.

Image first turn: the expensive part is the warm-up, not turn 1. Turn 1 reuses the warm-up's prefix (38 new tokens). The one-time cost is the 17.1 s warm-up that Studio waits for before Send is enabled (per `spec/studio-attachment-latency`). Splash cold-request prefill for the same image was 10.5 s (`imgres original`, after the system prefix was warm). The 17 s figure includes a cold system prefix.

## R7: image token count and cost by resolution
Splash preparation (`prepare_inkling`, `server/images.py:275`) run on CPU with `cpu_prepare.py`, plus the live single-turn prefill (`imgres`, max_tokens 1):

| resolution (long side) | file bytes | content px | image tokens (engine) | image tokens (live: prompt minus text-only) | prepare ms (CPU) | Splash prefill ms (live) | wire body bytes |
|---|---|---|---|---|---|---|---|
| 256 | 15 KB | 256x192 | 35 | 38 | 0.3 | 425 | 29.5 KB |
| 512 | 51 KB | 512x384 | 130 | 133 | 0.9 | 771 | 76.9 KB |
| 1024 | 173 KB | 1024x768 | 520 | 523 | 3.8 | 1415 | 239 KB |
| 2048 | 655 KB | 2048x1536 | 2028 | 2031 | 14.1 | 5148 | 882 KB |
| original 4032x3024 | 2.23 MB | 2933x2200 (scaled to budget) | 4070 | 4073 | 80.0 | 10460 | 2.98 MB |

Text-only baseline: 2739 prompt tokens, 211 ms. Full-size photos land on the per-image cap (`MAX_PIXELS` 4,194,304 at `server/images.py:34`, `max_patches` at 118-122, `inkling_size` at 208-248; 4096 tokens per image). The image is then ~2.5 ms of prefill per token (about 390 tok/s), with the rest of the cost in the vision encode, which the counters cannot split from LLM prefill. Vision-encoder time per image is not directly exposed: `splash_image_encodes_total` counts encodes but has no time, and `splash_images_seconds` (count 255, sum 0.012 s) does not measure the projector. Treat the vision part as "not separately measured". Image preparation on the CPU is 80 ms at full size, negligible.

## R6: image upload path (studio.html and gateway)
- Client: `addFiles` (studio.html:2945-2976) reads the original file with `FileReader.readAsDataURL` and sends it unchanged. There is no resize or re-encode. The only limits are the type check (2958), `imageMax()` = `modelLimits.image_bytes` 32 MiB (707), and the caps list in `models.json`. Browser encode time was not measured (no browser run here). Python `base64` of 2.23 MB takes a few ms; the browser cost is not separately measured.
- Warm-up: `prefillMedia` (studio.html:2706-2740ish) sends the media-only request with `stream:false, max_tokens:8` and the MEDIA_CONTEXT text (1531). Measured: 17.1 s, one encode, no error.
- Gateway: `do_POST` reads the whole body by `Content-Length` (studio_gateway.py:229-232), then `_proxy` streams back (328-348). No size limit of its own; the Splash limits are `request_bytes` 128 MiB, `images` 128, `image_bytes` 32 MiB (`/v1/models`).
- Failure modes observed: none. All status 200, no `error` fields, no non-JSON replies in `data/r7.jsonl` or `data/extra.jsonl`. Limits were not stressed (a 2.2 MB photo is 7% of `image_bytes`).

## R5: LAN versus loopback (`data/extra.jsonl`)
| probe | loopback 127.0.0.1 | LAN 192.168.29.199 |
|---|---|---|
| page GET `/` (203,752 bytes) | 0.9 ms | 11.6 ms |
| streaming, same warm body, first visible | 1282 ms | 1036 ms |
| max gap between SSE events | 229 ms | 156 ms |
| events with gap >30 ms | 23 | 20 |

No LAN penalty measurable. The 150-230 ms gaps occur on both paths and match decode gaps (`splash_decode_gap_p50_milliseconds` 65 ms, p99 262 ms), i.e. model speed, not transport. Code checked: the gateway uses `ThreadingHTTPServer` with raw unbuffered writes, `Connection: close`, no compression, and does not set TCP_NODELAY (studio_gateway.py:14, 145-150, 342, 358). Nagle could matter on the phone path but was not measured. **Not tested**: a real phone or other device over Wi-Fi (Q2 still open). The LAN test here goes through the Mac's en0 stack, not a wireless hop. `MODEL_MANAGER` uses `location.hostname:18822` (studio.html:3469), which is only relevant for remote model-manager calls, not for chat TTFT.

## R3: paired prefix-cache tests (`data/samples.jsonl`, batches effort_change, date_change, purge_switch)
- Effort change (high to low in the same chat), 3 pairs: second request 508-517 new tokens, cached 2688 (not 2752), prefill 1.08-1.12 s, ttft_any 1207-1288 ms vs 220-252 ms for the first. **Prefix invalidated from the effort line onward**: cost ~1.0 s per change. This matches the profile note (`models.json` reasoning note: changing effort "rereads the chat once"). Thinking on/off does not change the body (see above), so it does not reread.
- Date change (resume a chat on a new day), 3 pairs: 303-449 new tokens, prefill 0.71-0.95 s, ttft_any 891-1097 ms vs ~250 ms. The date sits inside the system prompt (studio.html:1593, 1599), so the chat history after it re-prefills.
- Studio purge on chat switch, 3 pairs: the purge call succeeded (HTTP 200, `erased_blocks` 40-2625 per run). The return to chat X re-prefilled 398-448 tokens (prefill 0.97-1.03 s, ttft_any 1087-1242 ms). In the no-purge `switch` batches, 3 of 3 returned to the cached 3136 (60 new tokens, 0.56 s), but one returned with 419 new tokens (1.40 s). So eviction happens with and without the purge; the purge makes it the normal case. Estimated cost of the purge: ~0.5-0.6 s per chat switch.

## R3 cause list with file:line (for R4)
1. Effort change invalidates the prefix from the effort line on: `studio.html:1666` (`reasoning_effort = effortNow()`), `models.json` reasoning note.
2. Date line sits mid-prompt: `studio.html:1593` (`Today's date is ...`), `studio.html:1599` (`c.date` set once per chat, so resuming a chat on a later day rewrites it).
3. Chat-switch purge: `studio.html:818` (`purgeSharedPrefix(chatEpoch, chat.date, chat.id)`), `studio.html:2247-2282`.
4. Window trim (`c.win`) moves the start of history forward once `from(start) > budget`: `studio.html:1635-1642`. Budget = `(65536 - min(max_tokens, 32768)) * 3.5` characters minus system size, so ~110k characters (~30k tokens) at the default max_tokens. Estimated, not triggered in these tests.
5. Per-turn policy system message before each user turn: `studio.html:1625-1631`, text `studio.html:1573-1583`. It is byte-stable (`8565be49`), so it did not cause misses in these tests.
6. Thinking toggle does not change the body: `studio.html:1663-1668`, `studio.html:2077`, `studio.html:3070-3080` (`thinkPill` onclick). Not a cause (it is a display toggle).
7. Tool list changes: not observed. Tools hash `d768a5f0` constant across all logged requests and this session.
8. `cache_salt` constant (`studio.html:1655`).

## R4: ranked causes by ms that can be saved (TTFT = any first token)
Ranked by ms saved per occurrence on this box (300-600 tok/s prefill). Reasoning is excluded.

1. **Full-size photos are sent unscaled: 4073 image tokens, ~10.5 s prefill per photo (and the 17 s warm-up).** Down-scaling the long side to 1024 gives 523 tokens (1.4 s): saves ~9 s per photo on first send, and ~9 s for each new photo. 2048 gives 2031 tokens (5.1 s). **Fix**: resize in `addFiles` (`studio.html:2966-2972`) before `readAsDataURL`, e.g. long side 1024-2048 via canvas. **Quality trade-off**: fewer image tokens means less detail; AGENTS §8 forbids quality loss, so this needs the user's approval and an answer-quality check first. Touches `studio.html`, owned by `spec/studio-prompt-rewrite`.
2. **Cold system prefix (2752 tokens): 4.6 s extra on the first turn** (`first_turn-0`: 4894 ms vs ~250 ms warm). Only one cold sample was observed; the cause (engine evicting the shared prefix while idle) is not reproduced. Fix: keep the prefix warm (periodic warm-up request, owned by the engine side) and check whether `purgeSharedPrefix` at `studio.html:818` is the eviction source (see 4).
3. **Long chat history with a cold payload: 0.6k tok/s, so 77 s at 40k tokens; a warm prefix costs ~0.15 s.** Savings come entirely from keeping the prefix warm, so the fixes are the ones in 1-5 below. Speculative prefill (`studio.html:2321`, `S.speculate` default false, `studio.html:748`) could hide this for long chats if enabled.
4. **Chat-switch purge: ~0.5-0.6 s per switch back** (398-448 tokens re-prefilled vs 60). Fix: scope the purge to the chat being left, or drop it (`studio.html:818`, `2247-2282`). Owned by `spec/studio-prompt-rewrite` for the UI side.
5. **Effort change: ~1.0 s per change.** Fix: keep effort out of the early system line (move it to the last user turn) or make changing it deliberate; `studio.html:1666`, template behaviour in the profile note. Owned by `spec/studio-prompt-rewrite` (studio.html) and the engine template.
6. **Date line: 0.6-0.95 s when a chat is resumed on a later day.** Fix: move the date to the end of the prompt, or to the last user turn (`studio.html:1593`, `1599`). Owned by `spec/studio-prompt-rewrite`.
7. **History window trim** (`studio.html:1635-1642`): not triggered; estimated at ~30k tokens of history. When it fires, the whole history after the system prefix re-prefills (tens of seconds at 40k). Fix: trim in whole-turn steps that keep the earliest turns, or keep trimmed history as a prefix that stays cached.
8. Gateway overhead: 0 ms measurable. LAN: 0 ms measurable here (phone untested).
9. Thinking on/off: excluded per clarification; the body is identical.

## Service restart during the run
Between 09:15 and 10:06 the Splash server and gateway were restarted by another actor (PIDs 68635/68741 became 86193/86372). My first re-run of the tool-round and Thinking batches (10:06) hit connection refused and wrote nothing. This is not my action: I did not start, stop or restart anything. The re-run (`run_fix.sh`, `data/fix2.log`) succeeded after the services came back. Cache state after the restart may differ from earlier batches.

Note on batch names: `run_all.sh` used `tool_round-N` and `thinking_toggle-N`, but the harness registers `tool-N` and `think-N`, so the first pass raised KeyError and wrote nothing. `run_fix.sh` ran the correct names.

## Open items
- Q2 (phone / another device over Wi-Fi): not measured. The LAN test is local-stack only.
- Vision-encoder time per image: not separately exposed by Splash counters. Estimated only (see R7 table).
- Browser-side image encode and the warm-up send gate timing: not measured in a browser (`spec/studio-attachment-latency` has the browser numbers).
- Cold-prefix case (item 2) observed once.
- 32k cold ran once at 77 s, just inside the 118 s wrapper alarm.

## Exact commands (reproduce)
```
cd spec/studio-ttft-variance
python3 -I harness.py check                       # expect sys 0853d976, policy 8565be49, tools d768a5f0
./run_all.sh > data/run_all.log                   # R1 (20 locked batches, ~25 min incl. lock waits)
python3 analyze_r1.py > data/r1_table.txt         # R1 table, ttft_any
./run_r3.sh                                       # R3 paired: effort_change, date_change, purge_switch
./run_phase3.sh                                   # R7 prefill curve, image chat, resolution sweep, LAN
python3 analyze_r7.py                             # R7 tables
~/.kaplumba/splash-runtime/.venv/bin/python -I cpu_prepare.py SCR/imgs/*.jpg   # CPU image prep
```
Live-request rule: `run_locked.sh` / `run_locked_py.sh` wait for `~/.kaplumba/jobs/studio-live.lock`, hold it at most 118 s, and remove it on exit.
