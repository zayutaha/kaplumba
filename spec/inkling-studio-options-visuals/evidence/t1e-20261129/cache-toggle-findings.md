# Studio cache and SVG probe — 2026-11-29

One existing Inkling process served the test at `127.0.0.1:9321`; Studio at `127.0.0.1:18821`; isolated headless Firefox session `431faf48-2d09-4e72-928b-5a9f23a88353`. No second model was launched.

## Cache results

- Search toggle follow-up: 2,988 prompt tokens, 2,944 cached, 44 newly processed.
- Tools toggle follow-up: 3,005 prompt tokens, 2,944 cached, 61 newly processed.
- Thinking-on follow-up: 3,022 prompt tokens, 0 cached, 3,022 processed, `lost_state=true`, reported reusable token prefix 2,912.
- Thinking-off follow-up: 3,100 prompt tokens, 0 cached, 3,100 processed, `lost_state=true`, reported reusable token prefix 2,912.
- Exact `/apply-template` token arrays show adjacent LCP 2,936 tokens across the Thinking boundary, rounded to the engine's 2,912-prefix report. This is a template/request-identity or state-selection miss despite a long common token prefix. In the paired counter capture, `lost_state_misses` rose 1→2 and `kv_hit_tokens` 8,800→11,712; host memory pressure was `warning`, so do not interpret wall time as a clean speed comparison.
- Setting toggles themselves emitted no chat request. Search/Tools changes are already suffix-only and cache well; Thinking behavior is a separate unresolved path.

Evidence files alongside this note contain request bodies, exact rendered token IDs, counters, and browser screenshots. The UI currently tells the user that changing effort rereads the chat; the next step is a source audit to determine whether preserving state across effort changes can be safe without altering the selected Thinking behavior.

## UI checks

- Real browser drop handler accepted a PNG `File`, showed a removable image preview, and removal cleared it. This dispatched drag events to the composer; a physical Finder drag is still unverified.
- Skills list/read and user skill create/read/delete worked through the local gateway; Studio upload/save/delete also worked. Only built-in `svg-drawing` remained afterward.
- The forward-biased p-n circuit prompt read the drawing skill but never called `draw_svg`; it ended after 256 output tokens with 254 reasoning tokens and no visible answer/image. Screenshot `/tmp/inkling-pn-live.png`. This is a failed diagram probe, not a pass; the UI's max-token setting was 256 and must be raised before retry.
- Existing electric-dipole and galvanic-cell screenshots were visually inspected earlier. The p-n circuit should be compared with the official NCERT Class XII practical manual: https://ncert.nic.in/division/dek/pdf/Manual_Secondary_Stage_Physics_Laboratory_Kit-11%2612_EN.pdf (Fig. E15.2).

## Performance status

This browser turn reported 57.3 generated tokens/s (344 output tokens, TTFT 5.3 s), and did not draw the requested diagram. It does not pass the user’s 60+ sampled decode requirement. Historical baseline remains ~54–63 tok/s decode and ~588–624 tok/s cold prefill; neither 100 tok/s nor 1,000 tok/s is established. A full Metal build is currently blocked because the active developer directory is Command Line Tools and `xcrun` cannot find `metal`; no unbuilt shader candidate was deployed.
