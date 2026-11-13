# plan
Implement n-gram prompt-lookup proposals (match last n=3..2 tokens in context, propose the following up to 8 tokens); when a match exists, use it instead of (or spliced after) DFlash's block; q for exact acceptance = one-hot proposals under the existing exact rule (degenerate drafter handled per dflash-sampling degraded tests). Measure tau on chat-like, code and summarization prompts.
