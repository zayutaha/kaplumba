# Current result: speedup unproven

## User-provided interactive run — 2026-10-15

Command: `./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked`. With no prompt argument, this invocation entered interactive chat. The transcript reports 32k context capacity and 7001 ms model load time.

| Turn / prompt | Prefill tokens | Generated tokens | Ending context | TTFT (ms) | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| 1 / hi | 14 | 9 | 23 | 332 | 14.27 |
| 2 / how are you? | 18 | 16 | 57 | 427 | 14.56 |
| 3 / Cool! | 16 | 20 | 93 | 346 | 14.47 |
| 4 / No | 15 | 22 | 130 | 348 | 14.36 |
| 5 / Write a long para | 18 | 272 | 420 | 424 | 14.29 |
| 6 / cool! | 16 | 51 | 487 | 347 | 14.13 |

Reported session: **97 prefill tokens, 390 generated tokens, 27.3 seconds decode, 14.29 tok/s**. Per-turn range: 14.13–14.56 tok/s. The longest turn generated 272 tokens at 14.29 tok/s. The 22 tok/s target is unmet; reaching it from this session rate would require approximately 54% higher throughput. This short-context session does not measure the specified 16k workload.

The log reports 12,046,221,312 eligible/requested/attempted/locked weight-page bytes, with zero failed or evictable eligible bytes and `failure=none`. This confirms reported mlock success at load; it does not measure steady-state page faults, total physical footprint, swap growth, or a benefit from Metal residency queue attachment.

## What this establishes

No speedup has been demonstrated. There is no matching pre-change run, pinned binary/checkpoint hash, recorded environment, fixed seed, or alternating A/B control in this transcript. It therefore cannot prove either a positive gain or an exact zero gain. It does show that the user's current interactive experience is about 14.3 tok/s.

The newly implemented runtime change in this spec is restored residency queue attachment in the shared weight-loading path; it applies to chat too. Its throughput effect remains unmeasured. The attention threshold change corrected a stale test/comment to the existing 512 default; it did not introduce a runtime speed improvement. Scalar QKV extraction, GPU sampling/pipelining, and dispatch rolling already existed before this spec's implementation pass. No new MLP scheduling or submission optimization has been accepted here.

Passing kernel tests and rebuilding the release binary do not demonstrate a chat speedup. T1–T6 performance acceptance remains incomplete. Future measurements must compare actual chat sessions with the same model, full vocabulary, sampler settings, context lengths, and output budgets; preserve the original 22 tok/s target and exactness requirements.
