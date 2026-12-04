# Plan: Inkling 13k active-decode footprint check

## Data flow

The running Studio gateway sends a single controlled 13k-token conversation to the current API/backend. The coordinator alternates the original and fixed native binaries, restarting the same protocol-17 server configuration between arms. Each arm keeps the context resident while sampling memory and generation metrics. The deterministic parity arm uses the same prompt and fixed seed with exhaustive verification. After the last arm, restart on the fixed build and verify readiness.

```text
same 13k prompt -> original -> sample decode memory/speed --┐
same 13k prompt -> fixed   -> sample decode memory/speed --┴ repeat five pairs
same 13k prompt -> fixed-seed parity run on both builds
active status accounts + OS footprint -> explain 12.6 GiB
restore fixed build -> readiness check
```

## Touchpoints

- Original binary: `~/.kaplumba/work/inkling-2k-scratch-release/splash-baseline-installed` (SHA-256 recorded in the 2k notes).
- Fixed binary: the package engine at `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`, staged copy `/tmp/inkling-active-2k-check/candidate/splash` (both SHA-256 `935d6274...`). The similarly named `~/.kaplumba/work/inkling-active-2k-protocol17/splash` is an 846-byte shell launcher, not the native binary.
- Existing protocol-17 Python server and current resolved model package remain unchanged. Only the native binary selected for a test arm changes.
- Live API: `127.0.0.1:9321`; Studio gateways: ports 18821, 18826, 18830.
- Evidence and measured findings: this spec's `evidence/` and `implementation_notes.md`.

## Sequence and risks

1. Capture a byte-for-byte backup of the currently deployed fixed binary and record process/build identities.
2. Create a stable prompt whose tokenized context is 13k; use the API/runtime's reported token and cache counts as the source of truth. Use one model process at a time and interleave original/fixed arms.
3. Sample native memory accounts and OS physical footprint while tokens are actively decoding. Record token rates and TTFT from the same requests.
4. Run matched deterministic output parity with fixed seed and exhaustive verification. Exact parity is expected because the change only releases scratch after prefill.
5. Attribute resident bytes using status account deltas and process footprints. Read `kv.active_bytes`, `kv.allocated_bytes`, `kv.reclaimable_bytes`, page and window counts, and `memory_governor.accounts.kv` together. Trace the page/extent allocator and reclamation lifecycle in Splash source to explain the difference between live KV data and retained reusable capacity. Do not add RSS figures or claim a breakdown beyond what the instrumentation supports.
6. Restore the backed-up fixed binary, restart the backend, and verify both API and Studio readiness.

Risks: prefill scratch release is time-based, so sampling must begin after the prompt cache is resident and generation is underway. A request that reports a shorter cache than 13k is invalid and must be rerun. Host pressure or thermal changes can distort speed, so preserve ordered raw trials and compare medians/spread. A service-wide total may contain shared mappings; report the exact aggregation method and avoid double-counting.

## Requirement mapping

- R1 -> T1.
- R2 -> T1.
- R3 -> T1.
- R4 -> T2.
- R5 -> T3.
