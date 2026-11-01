# Actual bounded read-ahead candidate timing

Date: 2026-11-02. Offline analysis of the complete paired T5a.2 slot trace; no model/GPU. Reproduce with `ruby evidence/t5b3-alignment-audit-20261102/candidate_timing.rb` from repository root.

## Join and result

The script joins admitted `read_ahead_plan` candidates to `read_ahead_start` by source route, target block and expert; it then joins slot publication and subsequent same-key route hits/misses by block/pool/expert, constrained to request 1 decode route IDs. Candidate-plan/start matching is exact and unique.

```text
decode_routes=2448 admitted_plans=2234 starts=2234 published=1450 no_publication=784
first_access_before_publish=1450 (route_miss=1450, route_hit=0)
first_access_after_publish_hit=797 miss=208 no_later_use=445
start_to_first_access_before_publish_ms_min_median_p95_max=[0.623667, 1.312584, 1660.233959, 8900.358459]
start_to_publish_ms_min_median_p95_max=[1.598417, 7.9945, 1661.867375, 8902.382875]
publish_to_first_later_access_ms_min_median_p95_max=[61.295583, 581.069208, 3561.3685, 8996.552625]
```

For every candidate whose slot publication is visible in this trace, the first same-expert decode access after its read-ahead start was a route miss before publication. That means this trace does not show the current bounded candidate hiding its first demand; it may still provide residency for later access (797 first later accesses were hits). Another 784 admitted starts have no later slot publication in the captured event window; do not call all of these failures because the trace does not distinguish incomplete work at cutoff from other terminal conditions.

The narrow block-47→block-0 cross-cycle subset had 11 starts; only one candidate had a same-expert route in the next decode cycle. Its read-ahead began 1,866.204 ms before that route, but published 7.537 ms after the route miss. This is one trace observation, not a general latency estimate or proof of a device bottleneck.

## Interpretation and next experiment

This identifies a specific scheduling issue to test: candidate identity can be correct for later reuse while arriving too late to prevent the first same-cycle demand wait. The useful next optimization is to release verified/probable candidates earlier, with bounded staging and exact-demand priority, then measure native decode-wall deltas and readiness; wider concurrent read-ahead alone is not supported by T7.3r. This trace does not identify physical-device bytes, provide a finite-bandwidth counterfactual, or prove a causal predictor can know the same candidates earlier. T5b.3 finite-rate/staging replay remains open.

The first audit implementation asserted every admitted start must publish and failed on candidate `[source_route=21336, block=24, expert=107]`. That was too strong: observed trace cutoffs can contain admitted work without a publication event. The final script preserves and counts those 784 cases instead of mislabeling them.
