# T5b5f — observed serial/MTP target-token divergence

Date: 2026-10-24. Pinned checkpoint revision: `65c895314393431c09050b2e04e250836b3a6eb4`.
Source branch HEAD: `ef2c226e`; 22 dirty tracked files were present. Binary used
for the instrumented runs:
`33b01b989f7cee6154d873e2b357636f45e270cad67b3914f3ad108073728dab`.
Dirty source diff SHA-256 at run time:
`b5ca2e5fd7e0fd86003363f6cea6e6857e454249858a18dc41d3b212eec773b1`.

Both commands used the same prompt, seed defaults, greedy temperature, and
3-token output limit. Each process was launched directly and completed before
the next began. `KAPLUMBA_QWEN38_TRACE_TARGET_LOGITS=1` printed top-10 raw target
logits at each generated-token boundary; `/usr/bin/time -l` recorded footprint.

```bash
KAPLUMBA_QWEN38_TRACE_TARGET_LOGITS=1 /usr/bin/time -l \
  .worktrees/qwen38-target/release/kaplumba --backend qwen \
  --model ~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4 \
  --prompt 'What is 2+2?' --max-new-tokens 3 --temperature 0 --serial \
  --show-ids --metrics

KAPLUMBA_QWEN38_TRACE_TARGET_LOGITS=1 /usr/bin/time -l \
  .worktrees/qwen38-target/release/kaplumba --backend qwen \
  --model ~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4 \
  --prompt 'What is 2+2?' --max-new-tokens 3 --temperature 0 --mtp \
  --show-ids --metrics
```

Raw outputs: `t5b5f-serial-logits.log` and `t5b5f-mtp-logits.log`. The same
token prefix also appeared in the earlier 8-token runs (`t5b5f-serial-smoke.log`,
`t5b5f-mtp-smoke.log`).

## Confirmed mismatch

- Both modes first choose token 17 from the prompt row. Serial then chooses
  `248046` (`<|im_end|>`); MTP verification rejects its draft and returns token
  17, then at the next target row serial chooses `248046` while MTP chooses
  478. At that boundary the serial top logit was ID 248046 at 18.484375
  (`0x4193e000`); MTP's was ID 478 at 22.234375 (`0x41b1e000`).
- The 8-token serial run emitted
  `[17, 248046, 248046, 248046, 248046, 248046, 248046, 248046]`; MTP emitted
  `[17, 478, 220, 17, 283, 2972, 19, 332]`. The 3-token traces reproduce the
  first divergence at token index 1. No MTP draft token was accepted before
  this mismatch; this is not a speculative acceptance-rate effect.
- The prompt-row top-10 raw logits vary across independent runs, even with the
  same mode, but the first greedy token remains ID 17. The row after processing
  token 17 repeatedly has distinct greedy argmaxes by mode. This suggests
  state/workspace or route/cache divergence; it does not yet identify the
  responsible layer or establish which execution is faithful to the checkpoint.
- `/usr/bin/time -l` peak footprint: serial 17,657,936,296 B (16.44 GiB), MTP
  18,515,475,528 B (17.24 GiB). Both are under 18 GiB; both exceed the 16 GiB
  preference. Rates in this three-token smoke were serial 9.376 pp/s / 0.271
  tok/s and MTP 8.631 pp/s / 1.279 tok/s. These short rates are diagnostic only
  and fail both performance floors.

## Next diagnosis

The first output-visible divergence is the raw target-logit row after executing
the shared first token. Trace and compare the serial and MTP target states at
the same frozen prompt, token, route IDs, and cache contents: four-stream
embedding; PLE; attention/GDN state and residual; MoE input/route/output; and
final target logits. First establish whether the prompt terminal state is
identical before token 17. In parallel inspect the MTP proposal loop's workspace
swaps and failed-`RouteMiss` checkpoint/restore ownership. Do not pick either
token sequence as correct until that boundary trace is tied to the pinned
checkpoint. This proves a CLI no-loss failure; it does not finish T5b5f or
qualify the model.
