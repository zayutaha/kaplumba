# splash-chat-ab: A/B results

Old: `~/.kaplumba/bin/splash-chat.bak-stack` (before the stack wiring).
New: `~/.kaplumba/bin/splash-chat` after T1 (READ_AHEAD=baseline, VERIFY_ADAPTIVE_SAMPLED=1, SEQUENTIAL_SAMPLED dropped). Pre-edit copy: `splash-chat.bak-wire`.
Prompt: "Write a long paragraph about the history of science." Preset nothink, max tokens 1024. Fresh engine per run, order ABABAB x3, port 18831.

| run | old tok/s | new tok/s | old tokens | new tokens |
|-----|-----------|-----------|------------|------------|
| 1   | 15.2      | 17.8      | 408        | 308        |
| 2   | 16.1      | 16.9      | 396        | 408        |
| 3   | 15.4      | 17.7      | 333        | 407        |

Medians: old 15.4 tok/s (range 15.2 to 16.1). New 17.7 tok/s (range 16.9 to 17.8).
Ranges do not overlap. New is about 15% faster by median (17.7 / 15.4 = 1.15).

Verdict: the new splash-chat is faster than the old one, beyond the spread. Keep the new config. T3 (R1 revert) was skipped because the gap is outside the spread.

Caveats: reply lengths varied (308 to 408 tokens), so the 1024 cap was not reached. tok/s is the script's own figure from first token to end. Raw output: `run-{old,new}-{1,2,3}.txt`. Driver log: `driver.log`.
