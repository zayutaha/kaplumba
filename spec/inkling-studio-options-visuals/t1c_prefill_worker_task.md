Read `WORKER-RULES.md`, `spec/inkling-studio-options-visuals/spec.md`, `plan.md`, `tasks.md`, and the latest `implementation_notes.md`. Complete T1c only. Start from the installed Studio page copy provided in this worktree. Edit only `external/server/studio.html`. Do not edit gateway, server, engine, model, or launcher files. Do not stage or commit.

Investigate the reported repeated prompt prefill and implement a Studio-side fix where possible. Trace every call to `warm`, `prefill`, `runPrefill`, `resetLane`, prompt-token inspection, and progress UI. Model the cases: after an assistant reply with no draft, after a user pauses with a draft, after editing the draft, switching to another chat, creating a chat with the same system prompt, changing system text, and toggling Search/Tools/Thinking or other settings. Explain which cases should prefill new tokens and which should reuse a byte/token-identical prefix.

Requirements:
- A settings toggle or setting edit by itself sends zero `/v1/chat/completions` requests and does not change the current thread.
- Search/Tools keep their schemas stable and only change the hidden latest-turn policy suffix. Preserve Thinking's actual generation control and sampler values.
- Avoid speculative history-only warmups that reread a prompt when the current engine cache already holds it. Do not suppress required new user tokens or claim cache reuse from a stable `cache_salt` alone.
- Do not change model outputs, sampling, weights, KV values, or quality. Do not introduce extra sync work on the generation path.
- Add a deterministic mocked browser/network check for the transitions above. It must distinguish total prompt tokens from newly processed tokens reported by `prompt_progress` and test both cache hit and cache miss responses.
- Run inline JavaScript syntax checks and `git diff --check`. Do not start a model, contact ports 9321/18821, or run an inference request.

If the correct fix requires Splash engine changes rather than the Studio page, do not make an out-of-scope engine edit; give the precise root cause, prompt/cache evidence needed, and proposed next task. Finish with a concise report and status.
