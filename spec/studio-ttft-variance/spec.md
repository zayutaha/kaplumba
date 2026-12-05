# Studio TTFT variance — diagnosis

## Goal
The user reports that time-to-first-token in Studio (port 18821, Inkling 2 Mini via Splash on 9321) is
unpredictable: sometimes instant, sometimes ~1 s, sometimes "really long". Find out *why* each slow case
is slow, with measurements, and rank fixes by expected TTFT gain. Diagnosis only.

## Clarification (user, 2026-12-05) — overrides the framing above
TTFT here means time until the model emits ANY first token (reasoning included): prompt reading/prefill. Hidden
reasoning before the visible answer is NOT the complaint and must not be reported as a TTFT cause. Focus:
(a) long prompts, (b) prompts with images, (c) follow-up turns in a chat that already has images — is the image
re-encoded or re-prefilled each turn? (d) image processing speed: decode/resize, vision-encoder (projector)
embedding time, image-token prefill. The end goal is fixes that make these faster; this spec diagnoses and ranks.

## Non-goals / restrictions
- Do not modify the engine, gateway, studio.html, skills, launchers, or any file under `~/.kaplumba/bin`.
  (Another agent owns studio.html / studio_tools.py / skills for `spec/studio-prompt-rewrite`.)
- Do not start, stop or restart the model or a second model process. Use the already-running service only.
- Do not quantize KV, change sampler values, or propose anything that loses quality or adds hardware.
- One request at a time against the live service (single-user box; parallel requests distort timing).

## Requirements
1. R1 Collect TTFT samples for the realistic Studio request shapes: (a) first turn of a new chat,
   (b) follow-up in the same chat, (c) follow-up after switching to another chat and back,
   (d) a turn after a tool call round, (e) Thinking off vs on, (f) a turn with an image/PDF attachment
   if cheap to construct. ≥3 samples each, report median and spread.
2. R2 For each sample, measure time to first token of any kind (reasoning or content) and attribute it to: prompt tokens actually prefilled vs reused from the prefix
   cache, prefill rate, any queueing/lock wait, gateway overhead, and hidden reasoning tokens emitted
   before the first visible token (Thinking off still emitting reasoning counts as TTFT to the user).
3. R3 Identify what makes the prefix cache miss (system-prompt changes per turn, per-turn injected
   system messages, date string, tool list changes, cache_salt, history window trimming in
   `requestMessages`, etc.). Cite file:line for each cause.
4. R4 Report a ranked list of causes with measured or estimated ms impact and a proposed fix for each,
   flagging which fixes touch files owned by `spec/studio-prompt-rewrite`.

5. R5 Network devices (user, 2026-12-05): TTFT is "quite slow" when Studio is opened from another device on the
   LAN (gateway listens on 0.0.0.0:18821). Compare loopback vs the LAN address (curl from this Mac to its own
   LAN IP, and the page served to a LAN client) and attribute any extra delay: gateway buffering / chunked
   streaming / Nagle (TCP_NODELAY), keep-alive, compression, page-side warm-up and speculative prefill not
   firing on remote clients, asset sizes over the network, mDNS/DNS lookups, auth/origin checks.
6. R6 Image upload (user, 2026-12-05: "really really bad"): measure the path from picking an image to first
   token: client-side resize/encode, base64 size on the wire, gateway parsing and limits, image warm-up
   (spec/studio-attachment-latency), projector prefill time, and whether the warm-up is reused by the real send.
   Record any error or failure mode, not only time.
7. R7 Long prompts and image chats: TTFT and prefill tok/s at 1k/4k/8k/16k/32k prompt tokens, warm vs cold; image first turn vs follow-up turns 1–3 in the same chat (reused or re-encoded/re-prefilled, with evidence from Splash logs or usage); vision-encoder time per image and image-token count by resolution. Cite the engine/Splash code paths responsible.

## Acceptance criteria
- `implementation_notes.md` contains the raw sample table, the attribution, the ranked causes, and the
  exact commands used, reproducible by another agent.

## Open questions
- Q1 "Image upload is really bad": slow, failing, or poor results? Measure all three until the user answers.
- Q2 Which network devices (phone over Wi-Fi? another Mac?) and how slow? Use a LAN-address loopback test meanwhile.
