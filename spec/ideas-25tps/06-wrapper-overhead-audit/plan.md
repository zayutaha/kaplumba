# plan
Time the same 300-token generation three ways on one prompt: engine binary direct (its own timers), engine via server on localhost measured by a tiny client, and the splash-chat path. Attribute the gap: detokenize, JSON/SSE streaming, Python loop, sampling on CPU, first-token inclusion in tg/s. Fix the largest cheap one (e.g. batch SSE flushes, move detokenize off the hot path).
