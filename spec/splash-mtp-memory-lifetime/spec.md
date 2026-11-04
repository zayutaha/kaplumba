# Splash MTP memory lifetime and expert cache

## Goal

Reduce Qwen3.8 Flash Next MTP memory use by releasing prompt-only allocations after their last GPU consumer, retaining only scratch actually needed for generation. Make the reclaimed memory available to the expert cache where the governor permits, and measure whether this reduces SSD reads and improves sustained generation on distinct prose prompts, including 1,000-token outputs. Support the parent `splash-qfn-mtp-25tps` goal of consistent 25 tok/s; this spec does not assume memory savings alone will achieve it.

## Restrictions

- Preserve the target checkpoint, full target verification, greedy identity and distribution-exact sampled output; no KV quantization or quality loss.
- Preserve DFlash, target-only, concurrent lane, prompt, cancellation and memory-governor behavior. Do not bypass the 18 GiB process limit, engine model lock or host-pressure admission.
- Do not download the second abliterated shard: the user explicitly excluded it. Do not claim a matched-checkpoint result until the files are complete and verified.
- Do not replace a large resident cache with a smaller one and call the result a memory optimization; report fixed-cache and reinvested-cache results separately.

## Requirements

1. Inventory physical footprint and actual Metal allocations by owner and lifetime, including target, MTP, expert cache, both prefill workspaces, decode scratch and KV. Report peak and generation-phase measurements and distinguish bytes from GiB. Use a production-equivalent build; instrumented oracle retention is a separate configuration.
2. Give MTP decode bounded, explicitly owned scratch for every buffer and block record it needs, including Qwen's internal scratch. Generation after prompt retirement must never access a released arena or silently recreate a full prefill allocation. Preserve graph lifetimes until GPU completion, including failures and retries.
3. Retire prompt-only shared and Qwen prefill scratch after their last consumer; rebuild safely for the next prompt. Account for transient overlap, admission refusal, multiple active lanes, cancellation and no-MTP paths. Planning and reported allocated bytes must match actual allocations.
4. Within existing memory governance, make released capacity eligible for expert-cache growth without losing a usable cache on allocation failure. Measure cache occupancy, hits, demand bytes and exposed read wait; distinguish total disk activity from critical-path delay.
5. Prove correctness and measure interleaved baseline and candidate at equal expert-cache capacity, then at an admitted reinvested capacity. Use distinct tokenizer-backed prose prompts, including long contexts and at least 1,000 generated tokens, with temperature 0.7, top-p 0.80, top-k 20, min-p 0, presence penalty 1.5 and repetition penalty 1.0. Record prompt text or reproducible token IDs, seeds, output lengths, acceptance, rates and physical footprint. Include repeated independent A/B runs and spread.

## Acceptance criteria

- A production-equivalent MTP run completes prompt retirement and generation without a use-after-release or full-prefill-scratch reallocation; a second prompt, cancellation, rejection, lane reuse and allocation refusal work correctly. Tests exercise the actual production lifetime branch, and negative controls show that the relevant checks fail when broken.
- At equal expert-cache capacity and workload, generation-phase physical footprint decreases by at least 256 MiB relative to a controlled retain-scratch baseline. Report peak footprint as well; any shortfall leaves this criterion unmet. Stay below 18 GiB physical footprint throughout.
- Greedy output matches target-only output, and sampled distribution and state transactions pass the parent spec's exactness checks. No speed regression beyond measured A/B spread at equal cache capacity; report actual medians and spread.
- At reinvested capacity, report cache growth, SSD demand bytes, exposed wait and throughput versus the equal-capacity candidate. Do not claim SSD or 25 tok/s is fixed unless the measurements establish it across the workload.
- All commands, binaries, checkpoint identities, raw evidence, test negative controls and limits are recorded in implementation notes. The incomplete abliterated file and mixed checkpoint pair are labeled.

## Open questions

- The exact savings, safe scratch sizes, admitted cache growth and impact on SSD wait are unknown until measured.
- Which available complete checkpoint pair should be used for final matched-model acceptance remains unresolved; the currently runnable target pair and MTP originate from different variants. User authorization is required before downloading the explicitly excluded second shard.
