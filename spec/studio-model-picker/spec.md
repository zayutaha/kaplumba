# Studio local model picker

## Goal

Let the user choose among local models from Studio without editing launch scripts. Studio discovers model candidates in top-level folders under `~/.kaplumba/models`, skips drafter-only folders, and reports unsupported candidates as disabled with a reason. Selecting a supported model switches the single loaded backend while leaving the Studio page and saved chats available. The existing Inkling model remains a switch-back option, and the new Prime IQ3_M GGUF uses the same Inkling DFlash2 drafter and vision projector already validated for it.

## Non-goals / restrictions

- Do not load two model backends at once; switching stops the old backend before starting the new one.
- Do not change model weights, draft weights, sampling defaults, KV precision, or model quality behavior.
- Do not move or rewrite existing model files except for the explicitly requested Prime GGUF, already moved to `~/.kaplumba/models/inkling-2-mini-prime/`.
- Do not make network downloads an implicit part of switching. A model without locally available required files is disabled with its reason.
- Do not add Python product code; keep the model manager in Rust and the picker in the existing HTML/JavaScript Studio.
- Do not make the Studio page, chat history, attachments, or saved settings depend on a running engine during the switch.
- Do not show or offer DFlash2 draft checkpoints as target models.
- Only local model formats and model families supported by the installed Splash release can be enabled.

## Requirements

1. Scan only immediate child folders of `~/.kaplumba/models` as candidate roots; within each root, identify supported model files/directories without mistaking a DFlash2 checkpoint for a target model.
2. For each candidate, use Splash's local model preparation and model checks to identify its family and compatibility. Do not infer compatibility from a folder name.
3. Use the family-matched DFlash2 drafter. For Inkling Prime, reuse the exact existing Inkling DFlash2 draft and the existing BF16 `mmproj` file.
4. List enabled candidates and disabled candidates with a concise reason in a Studio model picker. Include the currently configured Inkling model as a selectable entry even though its source is outside the model folder.
5. On selection, stop accepting new inference work, stop the old backend, launch only the chosen model with the existing engine settings, and keep the Studio page and saved chats available. The gateway may restart with the backend so it reports the new model ID and capabilities. The picker must show loading/failure state and recover to the previous model if startup fails.
6. Preserve existing chats/settings and update the active model label/profile when the backend is ready.
7. Restrict model discovery and selection endpoints to Studio's same-origin local interface; reject path traversal, arbitrary filesystem paths, and unknown model IDs.
8. Verify discovery, draft-only exclusion, unsupported reasons, selection failure recovery, and a real-model switch smoke test. Confirm that only one backend process remains and the old model can be selected again.

## Acceptance criteria

- The live Studio picker lists the current Inkling model and the Prime IQ3_M model, both enabled; Prime is paired with the current Inkling drafter.
- A supported model switch completes with Studio staying open, then a new chat prompt receives a valid response.
- Switching back to the original model succeeds.
- At no point do two inference backends load simultaneously.
- Unsupported and draft-only entries behave as specified; malicious paths/IDs cannot select arbitrary files.
- Existing Studio smoke checks pass and the deployed files can be restored from a backup.

## Open questions

None. User confirmed the scope on 2026-11-30: immediate child model folders, one backend restart per switch while Studio stays open, unsupported entries disabled with a reason, and the current Inkling model retained as a switch-back option.
