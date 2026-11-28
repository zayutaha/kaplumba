# Implementation notes

- 2026-11-29: Source-matched profile on served Inkling build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` attributes 55.6% of 8K prefill GPU time to M32 MoE gate/up and down projections. M8 equivalents account for 50.3% of attributed sampled-decode GPU time. Baseline tables and caveats: `spec/inkling-sampled-profile/evidence/direct-harness-profile-2026-11-29.md`.
- This is a narrow experiment. It does not establish that the user’s 1,000 prompt tok/s or 100 sampled tok/s targets are reachable.
- No implementation or service change has been made yet.
