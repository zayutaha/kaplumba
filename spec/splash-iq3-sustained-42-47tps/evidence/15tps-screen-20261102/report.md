# Interim 15 tok/s tuning screen

Date: 2026-11-02. Purpose: pursue the user's immediate 15 tok/s goal before
continuing the longer 42/47 tok/s plan. The 128-token profiles below are
diagnostic screens. The dedicated 1,536-token baseline is the first sustained
comparison point; no candidate has passed 15 tok/s yet.

## Pinned run

- Model: resolved IQ3_S bundle `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.
- Splash source: `6b397bbee4220918bfc513f59527df2e7aef43f8`; binary SHA-256:
  `d512ac954a3e0d55abdf5ee38aee838d2ee0109e9e79df3627a440fb73aa5b69`.
- 9,200M expert memory, INT8 KV, FP32 state, DFlash/refit-8, auto rows,
  overlap execution, isolated block pools, ARC unless the row says otherwise,
  bounded:1 read-ahead, prefetch limit 1, staged MoE tile, `F_NOCACHE`, 8 ahead
  readers unless changed. Greedy, seed 42, 128 outputs, same frozen short
  prompt, explicit `reasoning_effort=none`.
- Throughput is native `/status` per-request `decode_output_tokens /
  decode_wall_ms`; TTFT excluded. Device-counter sampling and tracing were off.
  Raw receipts contain the before/after status counters and raw SSE bodies.

## Results

Warm means the second request in the same server process; it reused 32 prompt
tokens. Cold and warm values are not interchangeable. All rows completed 128
output tokens.

| Profile change from ARC/DFlash baseline | Cold tok/s | Warm tok/s |
|---|---:|---:|
| ARC/DFlash, 8 readers (baseline screen) | 11.7253 | — |
| 16 ahead readers | 8.1334 | 11.3507 |
| shared expert pools | 8.6880 | 9.4492 |
| read-ahead off | 7.8656 | 10.8783 |
| LRU cache policy | 8.1812 | 11.1524 |
| wide verify prior | 8.0868 | 11.3977 |
| 4 ahead readers | 8.0964 | 11.4924 |
| ARC/DFlash with service timing enabled | 8.2191 | 11.0226 |
| bounded read-ahead 6 / prefetch limit 6 | 10.4229 | — |
| verify all 8 rows | 8.1432 | — |

No tested setting reached 15 tok/s. The 11.7253 baseline is a single cold
request, so it is a best observation, not a stable median. The service-timing
instrumentation lowered the warm observation; do not treat it as a scored
throughput configuration.

The initial 11.2552 tok/s receipt used the server's default reasoning behavior
and generated reasoning-channel tokens. It is excluded from profile comparison.
An initial LRU attempt used an older Python server wrapper that rejected the
binary's status schema; it generated no valid receipt and is excluded.

## Read-path diagnostic

With `SPLASH_EXPERT_SERVICE_TIMING=1`, two requests completed at 8.2191 and
11.0226 tok/s. The cumulative `/status` counters after 256 outputs report:

- Demand source bytes: 66.20 GB (about 33.10 GB per 128 outputs).
- Prefetch source bytes: 9.51 GB (about 4.76 GB per 128 outputs), of which
  4.70 GB was later useful and 4.82 GB unused.
- Demand reader timing: 93,411 tasks; 21.13 s elapsed across batches and
  380.26 s summed service-task time across workers.
- Expert host-step work: 21.50 s summed across 4,752 loads; this overlaps other
  work and is not exposed request wait.
- Streamed-table decode hit rate: 60.6%; only 5,056 rows were read across the
  two requests, so enlarging that 31 MiB table cache is unlikely to explain the
  throughput gap.

These are source/worker counters, not process-attributed physical SSD bytes.
They show substantial read and worker activity, but do not prove the internal
SSD is saturated.

## Capacity limit found

A 9,800M expert-memory launch at 8,192 context was refused before serving a
request. The engine reported a 236.29 MiB minimum-budget deficit after planning
the 8,940 MiB expert arena. A prior 9,500M run did start, but selected only
8,185 context tokens and did not improve throughput (T7.3w). A larger useful
cache therefore needs post-prefill growth or a smaller context plan; it cannot
be treated as a simple launch-time increase.

## Next work

The configuration screens did not close the 22% gap from 11.73 to 15 tok/s.
The 4-row physical width attempt was rejected at the Metal compile gate, and
global slot retention remains blocked by the memory and replay results. Work
continues on read-path scheduling and safe phase-memory admission in isolated
worktrees. No model process remains running after these captures.

## Longer-run baseline and rejected width experiment

One baseline request used `max_tokens=1024` on the concise prompt above. It
ended naturally after **804 output tokens** and measured **11.0976 tok/s** by
native `/status`; it is a useful sustained diagnostic, but it does not satisfy
the ≥1,024-token milestone. Its raw receipt and SSE are
`iq3-width8-1024.receipt.json` and `iq3-width8-1024.raw`. The process memory
governor stayed active and did not permit growth. `footprint` showed a rounded
14 GB process footprint at the post-request sample; `/status` reported a
16,944,136,192-byte Metal allocation peak. These are different measurements;
the Metal peak is not OS `phys_footprint`. System swap decreased from
3,933.69 MiB to 3,901.69 MiB during this run.

The width-4 physical verify prototype was rejected before live testing. Its
C++ engine objects plus `verify-budget` and `model-configuration` tests built
and passed, but the production Metal library failed: `draft.metal` instantiates
an Apple MPP width-4 matrix descriptor that the SDK rejects (width must be a
multiple of 8 or 16), and `gdn.metal` requires eight simdgroups and indexes its
recurrence by all eight. The agent reverted the isolated worktree; no source
change or code commit remains. Do not retry by changing only the row-count
macro.

The concise prompt is unsuitable for a ≥1,024-token gate because it ended at
804 tokens. A dedicated prompt is now frozen at
`evidence/prompts/15tps-long-output.txt`; the gate requests 1,536 and rejects
natural EOS before 1,024. The 128-token short prompt remains for quick screens.

The first full long-prompt baseline used the frozen 1,536-token request and
completed all 1,536 tokens. Native `/status` measured **10.4094 tok/s** with
TTFT excluded. Prompt SHA-256 is
`a9e9e48c...` (full value is in the receipt). Raw receipt, SSE and campaign
record: `iq3-width8-long-baseline-r1.{receipt.json,raw,campaign.jsonl}`. This
is one baseline run, not a 15 tok/s pass or a three-run acceptance result.

## Target-only decode screen

On the same long prompt, target-only greedy decode produced 128 tokens in
13,785.794 ms by native `/status` (**9.2849 tok/s**, TTFT excluded). DFlash on
the same prompt and binary produced 128 tokens in 11,878.018 ms (**10.7762
tok/s**). Target-only was slower, so it is rejected as a speed profile. The
generated text matched the frozen greedy baseline prefix; token-ID identity was
not captured. Swap usage fell from 4,135.06 MiB to 4,119.06 MiB. This was a
single 128-token diagnostic, not acceptance. Receipt/raw/status:
`iq3-target-only-longprompt-128-r1.{receipt.json,raw,status.jsonl}`. The run
used the schema-7 integrated server; the earlier schema-mismatched wrapper run
remains excluded.

## MoE tile override screen

On the frozen long prompt and known-good binary `e123cbca…` (Splash source
`535f2bf`, same metallib as the staged control), forcing
`SPLASH_MOE_TILE=register` failed plan validation before serving:
`the register expert tile does not take q20 weights of 640 inputs`. No rate
result exists for that attempt.

With `SPLASH_MOE_TILE` unset, the native `/status` delta completed exactly 128
outputs in 19,681.33967 ms: **6.5036 tok/s**, versus the same-build staged
DFlash receipt at 10.7762 tok/s. Reconstructed generated text SHA-256 matched
the target-only screen (`b106bce9…`, 649 characters); token IDs and swap delta
were not captured, so no exactness or swap claim is made. The server and native
child were stopped after the request. Raw response, receipt and campaign record
are `iq3-moe-auto-longprompt-128-r2.{raw,receipt.json,campaign.jsonl}`.

The whole-model register/auto override is rejected. Kernel legality inspection
found register gate/up K=2,560 is supported for both routed IQ3_S and shared
Q2_0, while down K=640 is unsupported for both. The current candidate is
opt-in `SPLASH_MOE_TILE=hybrid`: register/Table16 gate/up and staged down for
all experts. This needs a focused build and isolated Metal microbench before
another model screen. No 15 tok/s result has been reached.

## ExpertStore selector scratch reuse

Integrated Splash commit `bc978d2` reuses candidate-admission scratch vectors
and compacts active prediction rows in place. The agent ran the focused CPU
selector test, fail-first predicate sabotage, and a full separate build before
commit `cd8533d`; the integrated branch cherry-picked it as `bc978d2`. This
removes transient allocations but has no measured live speed claim.

## More rejected 128-token screens

All are diagnostics on the frozen long prompt, greedy seed 42, explicit
reasoning `none`; they do not meet the ≥1,024-token 15 tok/s gate.

| Change | Native rate | DFlash counters | Observation |
|---|---:|---:|---|
| `SPLASH_VERIFY_ROWS=fixed2` | 10.3375 tok/s | 72 drafted / 55 accepted | slower than auto |
| `SPLASH_VERIFY_ROWS=fixed3` | 10.0352 tok/s | 118 drafted / 69 accepted | slower than auto |
| early-stage reads off, r1 | 10.7529 tok/s | 91 / 67 | control |
| early-stage reads on, r1 | 10.0430 tok/s | 92 / 67 | 6.24% below off mean |
| early-stage reads off, r2 | 10.6692 tok/s | 92 / 67 | control |
| bounded read-ahead 2 / prefetch limit 2 | 10.5642 tok/s | 92 / 67 | rejected |

For the early-stage A/B, source code was candidate commit `6320bb9`; the change
was reverted as `cfabcfa`. The binary SHA was not captured before rebuilding.
Off/on/off decode host-step work totals were 8.863/9.734/8.938 s; these sums
overlap and are not wall time. Demand bytes stayed near 26.06 GB. This does not
support earlier issue timing as implemented.

For bounded:2, status counters show 23.142 GB demand plus 10.965 GB prefetch,
of which 6.314 GB became useful and 4.651 GB was unused; host-step work was
8.992 s and swap grew 77.88 MiB. More look-ahead increased traffic without a
rate gain. Status-before/after, request and raw files for these runs are kept
beside this report. No output-ID comparison was captured for these diagnostic
screens.

## Hybrid MoE kernel candidate

Integrated Splash commit `a8db468` adds opt-in `SPLASH_MOE_TILE=hybrid`:
Table16/register gate-up and staged down; default staged and full-register
behavior are unchanged. The combined root build is
`/private/tmp/splash-15-root-build/splash` (SHA-256
`7b0cfe50c0c33b2a61ea42b2e8acb2d41ea2468597b3654a366f89fadd84947c`), with
metallib SHA-256
`394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

The isolated `gguf-moe-benchmark` used
`SPLASH_MOE_TILE=hybrid .../gguf-moe-benchmark .../splash.metallib flash-next 20 iq3s iq3s q20`.
One sample (milliseconds/layer; hybrid vs staged):

| Shape | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|
| Random | 1.4173 / 1.4376 | 2.5379 / 2.6246 | 3.4556 / 3.6916 | 4.3014 / 4.6036 |
| Pooled | 0.6230 / 0.6191 | 1.0930 / 1.1471 | 1.5544 / 1.6413 | 2.0267 / 2.1110 |

`moe-hybrid` passes with MTL shader validation: selected expert IDs match the
fp64 and staged routes; both outputs are within the existing fp64 projection
and rounding bounds. Staged-vs-hybrid BF16 values differ at 1,124/20,480
positions, maximum absolute difference 0.00012207031. This validates the
kernel-level tolerance, not end-to-end token identity. The combined root
build's `execution-plans`, `moe-trace`, `moe-hybrid`, `ssd-readers` and
`verify-budget` tests pass. No model screen has been run on this candidate yet;
the next step is a native 128-output screen followed by a separate unscored
token-trace parity pass if the rate improves.

## 2026-11-03 — hybrid, verify cadence, and reader screens

The combined binary was run with the schema-7 server from
`/private/tmp/splash-s2-integrated` and the existing Python environment from
`/private/tmp/splash-t3b1-worktree`. All requests used the frozen prompt, greedy
seed 42, 128 output tokens, 9,200M expert cache, DFlash, INT8 KV, FP32 state,
8 ahead readers, and native schema-7 `/status`. These are short screens, not
sustained acceptance or exact-token parity evidence.

| Profile | Decode wall | Rate | Drafted/accepted |
|---|---:|---:|---:|
| Hybrid, exploration default 32, 32 SSD readers | 11,729.929 ms | 10.9123 tok/s | 94/68 |
| Hybrid, exploration 0, 32 SSD readers | 11,345.800 ms | **11.2817 tok/s** | 90/70 |
| Hybrid, exploration 0, 16 SSD readers | 11,622.033 ms | 11.0136 tok/s | 86/68 |
| Hybrid, exploration 0, 48 SSD readers | 11,525.996 ms | 11.1053 tok/s | 90/70 |

The best row reported 11,741 ms total decode GPU time and 11,766 ms model-timing
wall, so current evidence points to GPU work rather than reader pickup as the
main bottleneck. Reader counts 16 and 48 did not help. The 11.2817 tok/s result
has no token-ID trace and does not pass the sustained or zero-swap gate. One
hybrid server load increased system swap by about 2.0 GiB before its request;
swap fell during the scored interval. Memory pressure was reported as
`warning` during the screens.

The user has reinstated **50 tok/s** as the active completion target. This
supersedes the interim 15 tok/s screen as a completion criterion; 42/47 are not
completion for this goal. No live 50 tok/s result exists. Further reader-count
tuning is deprioritized; the next work attacks the GPU-bound B1 target/MoE path.
