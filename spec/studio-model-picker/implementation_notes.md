# Implementation notes

- 2026-11-30: Moved `/Users/zayaantaha/Downloads/Inkling-2-Mini-Prime-IQ3_M(1).gguf` to `~/.kaplumba/models/inkling-2-mini-prime/Inkling-2-Mini-Prime-IQ3_M.gguf` as requested.
- Prepared the Prime GGUF using the exact currently installed Inkling DFlash2 draft (`.../splash-models/.resolved/eab4ca3e647a3759972b22fad911a8e2f9ac19cb07fc520da3cf9df2e1630c26/draft`) and existing `~/Downloads/mmproj-Inkling-2-Mini-BF16.gguf`. Splash preparation passed and returned `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/b362dc15b109f93f019e0a3da200bbd24534d8806af797d657bb57d493454f14`.
- Prepared `model.json` reports family `Inkling-2-Mini`, target format `gguf`, vision format `gguf`, and the same existing drafter path. This validates metadata/family compatibility but is not a runtime inference test.
- The current live backend remains `local/inkling-2-mini` on port 9321; `/status` showed zero active requests. No backend switch/restart has been done yet.
- Studio source copies: live gateway/page are under `~/.kaplumba/bin/stack-s93/root/server`; current matching checked-in copies are `spec/studio-rich-components/work/studio_gateway.py` and `studio.html`. The launcher deployed at `~/.kaplumba/bin/splash-studio` has its checked-in base under `spec/studio-pdf-attachments/gateway/splash-studio`.
- Preserve the existing engine launch flags: max-memory 17G, max-context 65536, BF16 KV, verify rows auto, max-cache-disk 4G, expert-memory 8G, max concurrent requests 2.
