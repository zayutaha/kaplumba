I inspected the Splash checkout, but the implementation patch is not yet written. The checkout already has uncommitted changes to the expert store and related runtime files, which I preserved.

The agreed design targets median decode throughput of at least 50 tok/s over 1,000-plus generated tokens, with zero swap growth and peak physical footprint at or below 18 GiB. It uses three read-ahead banks, immutable reader-task data, delayed arena reservations, and request-scoped history cleared at request boundaries, cancellation, and restore.

Please answer the three design questions I sent about candidate selection, staging capacity, and the numeric `--verify-rows` option. Once those are settled, please confirm the resulting design so I can write the specification and implement it. The supplied [AGENTS.md](/Users/zayaantaha/coding/kaplumba/AGENTS.md) requires: “Summarize the agreed answers for the user and get explicit confirmation **before** opening a spec folder.”

The checkout’s Git metadata is outside this session’s writable sandbox, so I cannot create the per-step commits required by that file in the existing checkout.