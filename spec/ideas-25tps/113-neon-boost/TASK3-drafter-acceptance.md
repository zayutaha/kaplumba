# Spec 113c — Which drafter gives the most accepted tokens per cycle? DFlash2 vs DSpark vs native MTP (Q4_0 / Q8_0)

Context: `BRIEF.md` (same folder) + `~/.kaplumba/jobs/qwen38-iq3-boost/REPORT2.md` (your own NO-GO: the binding factor is
cache hit rate; the only other lever left is tau = accepted tokens per cycle; 30 tok/s on varied prose needs tau >= ~3.2).
NEW rule from the owner: the DRAFTER may have its own memory on top of the target's 12 GB (so a bigger drafter, e.g.
MTP Q8 ~4.1 GB, is allowed, and moving the drafter out of the 12 GB frees ~1 GB for expert slots).
Job dir: `~/.kaplumba/jobs/qwen38-iq3-boost/` (append to STATUS.md; label MEASURED / DERIVED). Never fabricate.
One model process at a time; ALWAYS restore Studio (Inkling) after any model run; kill only your own process group.
Do not touch `~/.kaplumba/dev/*` source trees except by building/running; do not modify model files.

## Drafters (target = `~/.kaplumba/models/.qwen38-sc117/IQ3_S/*.gguf`, same for all arms)
- A. DFlash2 (current production drafter): incoai safetensors `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/`,
  and/or the GGUF drafts in `~/.kaplumba/models/SC117-DFlash2-Q8_0/` (check which files are draft-only).
- B. DSpark: `~/.kaplumba/models/drafters/dspark/` (safetensors, being downloaded; check `drafters/fetch.log` for OK).
  Prior partial result (one 48-token prompt, verify-rows all): DSpark 35/91 accepted vs DFlash2 37/77 —
  `~/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen-next-dspark/` (its engine commits are lost; llama.cpp has dspark.cpp).
- C. Native MTP head Q4_0 and D. Q8_0: `~/.kaplumba/models/drafters/mtp/` (verify SHA256 against
  `~/.kaplumba/models/.qwen38-sc117/SC117.json`: Q4_0 70da3535…, Q8_0 713b16d7…). Earlier llama.cpp MTP attempt showed
  0 acceptance (`~/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen38-streamed-mtp/`) — treat that as a bug to rule out, not a result.
- E. If supported: MTP chained before DFlash2/DSpark (MTP proposes token 1, block drafter the rest).

## Tool
`~/.kaplumba/dev/llama.cpp-qwen4` (has src/models/dflash2.cpp, dspark.cpp, `--mtp`, `--spec-type`, `--spec-draft-*`).
Build if needed (Metal). Use llama-server and read per-request `draft_n` / `draft_n_accepted`, or add logging of
per-position acceptance if available. Speed in llama.cpp is NOT the metric (it streams experts badly on 24 GB) —
acceptance is. First do a 32-token smoke per arm and time it; budget tokens so the whole study fits in ~3 hours.
If llama.cpp is too slow, report the measured rate and propose the cheapest alternative before spending hours.

## Measurement (per arm)
- Prompts: story, explanatory_essay, argument (bench/prompts.json) + 2 Studio-style chats using Studio's DEFAULT
  system prompt and tool schemas (fetch from the running Studio gateway: `GET :18821/studio/tools`, and the
  `studioSystemPrompt` builder in `~/.kaplumba/studio-runtime/server/studio.html`; record exactly what you used).
- Modes: greedy (temperature 0, thinking off) AND Studio sampled defaults (read Studio's field defaults; thinking as
  Studio default). Same seeds across arms.
- Same draft block length / max draft per arm where the drafter allows; also report each drafter's best setting.
- Report per arm: drafted, accepted, acceptance per drafted token, tau (accepted tokens per verify cycle incl. bonus),
  per-position acceptance if obtainable, drafter memory (file size + RSS delta), drafter ms/cycle.
- Identity: greedy output of every arm must equal target-only greedy for the same prompt (spec decoding must be exact).
  Sabotage: corrupt one draft token acceptance check (or force-accept) on one run ⇒ identity must fail.

## Deliverable
`JOB/REPORT3.md`: bottom line first — table of tau per arm (greedy prose / sampled Studio), winner, and the DERIVED
tok/s for the splash engine using REPORT2's bound (MB/token = miss_rate × unique-experts × 2 MB / tau, measured
6.01 GB/s), with the drafter moved out of the 12 GB (arena +drafter size). Say plainly whether any arm reaches tau ≥ 3.2.
Copy to the spec folder as `implementation_notes-113c.md`.
