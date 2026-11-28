# Studio native-server profile attempt — 2026-11-28

## Identity and settings

- Studio gateway: `127.0.0.1:18821`; Splash native server: `127.0.0.1:9321`.
- Installed engine executable: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`.
- Model target SHA-256: `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`; layout SHA-256: `7c5b89bd0dc9bdab18863b12be93614562ad72a0d8e0a3c43191eaa4622538a3`; build id: `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`.
- Exact serving configuration retained 8 GiB expert cap, 17 GiB memory limit, 17,408 context, BF16 KV (`quantization: none`), verify rows auto, one request, disk state cache zero.
- Environment variables were set directly on the Python server process, whose `server/runtime.py` uses `subprocess.Popen(command, ...)` without an `env` override; the engine inherits its environment. Only one model process ran.

## Attempts and outcomes

1. Started the installed service with `KAPLUMBA_DECODE_TIMELINE=1`. Sent a sampled request through Studio: 55-token prose prompt, seed 1, temperature 1 / top-p 1 / top-k 50, Thinking high, 256 output tokens, unique cache salt. Stream completed (52.7 tok/s as measured by the harness; do not compare as a clean baseline). Server emitted ordinary request logs but no `DECODE TIMELINE` report.
2. Restarted with `KAPLUMBA_GPU_PROFILE=1` only. Sent a unique-salt 7,892-token prompt and one output token. Server completed with 13.02 s TTFT and 7,892 processed / 0 cached tokens (about 606.5 prefill tok/s from progress), but emitted no `GPU PROFILE` table.
3. `strings` on the installed `engine/splash` found none of `KAPLUMBA_GPU_PROFILE`, `KAPLUMBA_DECODE_TIMELINE`, `KAPLUMBA_DECODE_PROFILE`, `GPU PROFILE`, or `DECODE TIMELINE`.

Conclusion: these Rust-repository environment hooks are absent from the installed Splash binary/native route, so the attempts did not yield GPU or decode attribution. Their rates are not optimization evidence; use the earlier unprofiled baseline for speed. Follow-up source inspection found the exact source-matching C++/Metal checkout and its direct `decode-profile` harness; see the amended spec and T3 assessment. No source, installed binary, launcher, UI, model, or sampling configuration was changed.

## Restore proof

Restarted the original command without profile environment variables. `/status` returned ready, model/build hashes and BF16 no-quantization identity matched, expert cap was `8,589,784,592` bytes, system pressure was normal, Studio root returned HTTP 200, and port 3000 had no listener.
