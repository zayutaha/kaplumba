# IQ3_S target expert repack attribution

This note corrects the earlier claim that the 13.755 ms `moe_expert_load`
profile was from another target. It is from the current Qwen3.8-Flash-Next
IQ3_S target, using the temporary model root `/private/tmp/qfn-mtp-prefill-check`
and the abliterated Q8_0 MTP draft. The target and draft checkpoints are mixed;
that caveat does not change the target GGUF layout being profiled.

The profile artifact has 48 target-verify `moe_expert_load` dispatches. They map
one-to-one, in order, to target blocks 0–47:

1. `Qwen4ExpTarget::addVerify` iterates `index` from 0 to `geometry_.layers`
   and calls `ops::MoE::add` once per block.
2. `MoE::add` calls the streamed block's `addLoad` once. Mixed format geometry
   sets `streamAll=true`, including the singleton layouts.
3. For this one-lane profile, verify rows are 8 and top-k is 10, so at most 80
   experts are routable per block. The default staging holds 320 places
   (`4 lanes × 8 verify rows × top-k 10`), and each block therefore has one
   load round and one load dispatch.
4. `CommandGraph` preserves append order. Dispatch profiling serially commits
   and records each dispatch in order, so the load ordinal equals the block
   index. The MTP draft, target-verify, and commit stages are separately
   labeled in the profile artifact.

The layout join uses block IDs and unique per-slot arena-byte signatures from
the complete paired IQ3_S trace (`t5a2-paired-128`, resolved model layout SHA
`df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`). These
signatures distinguish the seven recorded layouts. The paired trace is a
separate workload; it provides block-to-layout identity, not same-cycle demand
correlation with the sampled profile.

| Layout | Blocks | Load calls | Total GPU time | Mean per call |
|---|---:|---:|---:|---:|
| IQ3_XXS / IQ3_XXS / IQ4_NL | 14 | 14 | 3.968 ms | 0.283 ms |
| IQ2_S / IQ2_S / Q2_0 | 5 | 5 | 1.324 ms | 0.265 ms |
| IQ2_S / IQ2_S / IQ4_NL | 15 | 15 | 3.538 ms | 0.236 ms |
| IQ3_XXS / IQ3_XXS / Q2_0 | 3 | 3 | 0.621 ms | 0.207 ms |
| IQ3_S / IQ3_S / IQ4_NL | 9 | 9 | 3.842 ms | 0.427 ms |
| IQ3_S / IQ3_S / Q2_0 | 1 | 1 | 0.103 ms | 0.103 ms |
| IQ4_XS / IQ4_XS / IQ4_NL | 1 | 1 | 0.358 ms | 0.358 ms |
| **Total** | **48** | **48** | **13.755 ms** | **0.287 ms** |

The least-cost whole-layout omission needed to fit a sidecar within the reported
44 GiB free space is IQ2_S / IQ2_S / Q2_0. Retaining the other six layouts
requires about 43.72 GiB and covers 12.431 ms (90.4%) of this profile's
repack dispatch time. That is an upper bound, not a measured throughput gain:
the profile's 604 ms fused cycle includes host and command waits, and repack
dispatch attribution is not wall-time decomposition. This subset still adds
about 0.69 GB of source payload across the separate 128-token trace due to
IQ3_S plane expansion. No sidecar prototype is recommended until a direct-read
path and end-to-end A/B can justify nearly all available disk space.

## Next bottleneck and a falsifiable gate

The target-verify dispatch list totals 60.562 ms across all dispatches; the
48 repack dispatches are 13.755 ms. Even deleting every repack dispatch could
remove at most 2.28% of the 604 ms fused cycle in this profile. The saved
per-layout numbers show that sidecar work cannot be the route to the requested
42–47 tok/s.

The paired production trace records 28.471 GB of non-speculative source extents
over 128 output IDs (222.4 MB/output); a separate physical-device screen
measured 239.8 MB/output during decode. A 3.35 GB/s direct random-read screen
implies a source budget of 79.8 MB/output at 42 tok/s and 71.3 MB/output at
47 tok/s. If every paired-trace extent reached storage, that requires roughly
64–68% fewer bytes; using the measured decode window instead requires 67–70%.
The physical counter is system-wide and traces are separate runs, so these are
conditional byte targets, not process-attributed limits.

The relevant runtime path is the per-block `ExpertStore::addLoad` host step:
it waits for routed expert source ranges to be staged before submitting the
GPU repack. Existing reader-count screens plateau by 8–16 workers, so adding
readers alone is not a credible large lever. The next candidate worth pursuing
is a route predictor only if it reaches the required byte reduction under the
fixed cache and staging budgets. Gate it with held-out traces before runtime
admission: count only candidates ready by their actual demand deadline, include
source-range byte costs and slot evictions, and require at least 68% fewer
critical-path source bytes on held-out current-target requests. A failure
ends this predictor path without a GPU A/B; a pass justifies the controlled
end-to-end screen. This directly tests whether prediction can plausibly reach
42 tok/s rather than merely improving route classification accuracy.
