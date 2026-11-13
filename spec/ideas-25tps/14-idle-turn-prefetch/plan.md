# plan
Between turns the engine idles for seconds while the user reads/types. Use it: (a) read back into cache the top experts by this conversation's frequency that were evicted during the last reply's tail; (b) keep them pinned through the next prefill's early layers so the reply starts warm. Measure first-200-token tg/s of the next turn, ABAB on a scripted 3-turn chat.
