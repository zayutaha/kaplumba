# Implementation notes

## 2026-11-28

- Port 3000 was stopped at the user's request. Splash Inkling remains ready on port 9321. The existing `splash-studio` default path launches the Qwen service from `splash-chat`; connect mode must bypass that path and open the native Splash UI at the connected backend root.
- Splash's `GET /` returns HTTP 200 with the native Splash chat page; `GET /status` currently reports ready and 17,408 context tokens. The existing Kaplumba process reports 16,384, but port 3000 is stopped and is not used for acceptance.
