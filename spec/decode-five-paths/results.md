# Current result: speedup unproven

## Measured chat baseline and GPU attribution

After the user explicitly authorized loading despite the low-memory warning, three fixed-seed, three-turn `--chat` sessions each generated 768 tokens: **14.29, 14.40, 14.47 tok/s** (median **14.40**). Generated text matched across the three runs. System swap did not grow. Separate automatic-chat PTY smoke passed.

Warmed token timing: median CPU encode 1.89 ms, remaining GPU wait 66.96 ms. Synchronized GPU attribution placed MLP gate/up at 38.16% and down projection at 19.56%, combined **57.72%**; device sampling was 0.44%. Prioritize MLP projection work, but confirm any candidate on uninstrumented chat. No optimization or 22 tok/s result is established. Detailed commands, caveats, hashes and raw logs: `evidence/chat-profile.md` and `evidence/chat-profile-runs/`.

## Follow-up: what went wrong in this implementation pass

1. Most proposed paths already existed; their presence was not a new optimization. No new MLP scheduling or submission candidate was accepted, and no full-model A/B was completed.
2. The new residency attachment selected the loader queue. Actual chat inference uses a separately created `TextModel::forward_queue`, which was never attached to the set by this change.
3. The attachment test checked allocation count and a forced builder error, without verifying the actual inference queue or successful attachment call. It could not establish the claimed production wiring.
4. Broad testing consumed time in unrelated `dflash_golden` work; passing those tests could not answer whether ordinary chat decode became faster.

These findings explain why the work did not establish the promised outcome. They do not prove that the residency mismatch caused the observed throughput or that fixing it will reach 22 tok/s. The user requested a spec amendment only after the static audit; runtime fixes and performance experiments remain pending.

The user subsequently authorized T4d implementation. T4d now attaches the set to the model inference queue and owns detach lifetime. Focused and library tests pass; workspace test binaries compile. This does not establish a speed change. Full-model A/B remains pending because available memory was below the mandatory model-load threshold.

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

The newly implemented runtime change in this spec is residency queue attachment in the shared weight-loading path. Chat invokes that loader, but the set is attached to the loader queue rather than chat's separate inference queue; the earlier claim that this was correctly wired into chat was too broad. Its throughput effect remains unmeasured. The attention threshold change corrected a stale test/comment to the existing 512 default; it did not introduce a runtime speed improvement. Scalar QKV extraction, GPU sampling/pipelining, and dispatch rolling already existed before this spec's implementation pass. No new MLP scheduling or submission optimization has been accepted here.

Passing kernel tests and rebuilding the release binary do not demonstrate a chat speedup. T1–T6 performance acceptance remains incomplete. Future measurements must compare actual chat sessions with the same model, full vocabulary, sampler settings, context lengths, and output budgets; preserve the original 22 tok/s target and exactness requirements.
