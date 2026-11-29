# Implementation notes

- Measurement scripts were throwaway Python streaming clients against http://127.0.0.1:18821/v1/chat/completions (model `local/inkling-2-mini`, temperature 0, max_tokens 700-1500); numbers in spec.md.
- 2026-11-29: Qwen engine comparison was done earlier on the same day (thinking off: 0 reasoning chunks).
