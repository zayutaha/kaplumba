# Studio TTFT variance — diagnosis

## Goal
The user reports that time-to-first-token in Studio (port 18821, Inkling 2 Mini via Splash on 9321) is
unpredictable: sometimes instant, sometimes ~1 s, sometimes "really long". Find out *why* each slow case
is slow, with measurements, and rank fixes by expected TTFT gain. Diagnosis only.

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
2. R2 For each sample, attribute TTFT to: prompt tokens actually prefilled vs reused from the prefix
   cache, prefill rate, any queueing/lock wait, gateway overhead, and hidden reasoning tokens emitted
   before the first visible token (Thinking off still emitting reasoning counts as TTFT to the user).
3. R3 Identify what makes the prefix cache miss (system-prompt changes per turn, per-turn injected
   system messages, date string, tool list changes, cache_salt, history window trimming in
   `requestMessages`, etc.). Cite file:line for each cause.
4. R4 Report a ranked list of causes with measured or estimated ms impact and a proposed fix for each,
   flagging which fixes touch files owned by `spec/studio-prompt-rewrite`.

## Acceptance criteria
- `implementation_notes.md` contains the raw sample table, the attribution, the ranked causes, and the
  exact commands used, reproducible by another agent.

## Open questions
- none
