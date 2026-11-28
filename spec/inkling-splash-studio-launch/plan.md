# Plan

## Design

The existing Splash native server already serves its own UI at `/` and exposes `/status`. Add an optional attach-only branch to the existing `splash-studio` script. It validates a loopback URL and a ready backend, then opens that backend's root page. It does not use `splash-chat.start_server` in connect mode. The existing default code path remains untouched.

## Touchpoints

- `~/.kaplumba/bin/splash-studio`: add `--connect URL`, loopback/readiness checks, browser open, and a no-open diagnostic.
- Live services: Kaplumba `:3000` remains stopped; Splash Inkling backend `:9321` remains running with exact BF16 KV and the currently selected 8 GiB expert cache.

## Sequence

1. Commit this spec folder.
2. Back up and edit the launcher.
3. Run connect-mode validation with and without `--no-open`; inspect processes and HTTP UI response.
4. Record outcome and commit the handover notes.

## Risks and fallback

If `/status` or loopback validation fails, do not fall through to the default model launch. Keep the existing `splash-studio` default behavior available without `--connect`.

## Requirement mapping

| Requirement | Task |
|---|---|
| R1–R4 launcher connect and preserve defaults | T1 |
| R5 live verification | T1 |
