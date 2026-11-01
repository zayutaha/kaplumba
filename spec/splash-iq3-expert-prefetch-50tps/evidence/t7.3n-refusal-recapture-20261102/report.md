# T7.3n — recapture of the 10,500 MiB memory refusal

Date: 2026-11-02. One direct native model startup attempt; the engine refused before Ready and before any request. No throughput value was produced.

## Reproduction identity

- Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`.
- Native binary: `/private/tmp/splash-s2-integrated-build/splash`, SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`.
- IQ3_S resolved directory `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`; `--max-context 8192`, `--expert-memory 10500M`, `--ple-memory 32M`, INT8 KV, FP32 state, DFlash, isolated ARC pools, overlap, staged tile, bounded:1 read-ahead, force-load enabled.
- Full direct server output: `launch.log`, 4,245 bytes, SHA-256 `c66cc20da7b7a1d8901a81ba551167efa3a50da5bca75c53396917fb199bef85`.

## Correct memory arithmetic

The launch output reported:

- Physical memory: `25,769,803,776` B (24 GiB).
- Recommended working set: `19,069,665,280` B; automatic margin: `1,073,741,824` B.
- **Hard budget:** `17,995,923,456` B.
- Fixed runtime: `18,563,768,088` B.
- Minimum dynamic runtime: `385,024,000` B.
- Minimum required: `18,948,792,088` B.
- **Deficit:** `952,868,632` B.

The subtraction that caused the prior correction was wrong for the field named `deficit`: `minimum required - fixed runtime = 385,024,000` B is exactly the minimum dynamic runtime. The reported deficit correctly uses the hard-budget limit: `18,948,792,088 - 17,995,923,456 = 952,868,632` B. Fixed runtime alone also exceeds that hard budget by `567,844,632` B. The refusal and exact deficit are now confirmed from primary launch output. The prior T7.3n correction commit `82f7a2da` is superseded on this point.

## Result and limit

The 10,500 MiB setting allocated a planned 4,800 expert slots (9,613 MiB arena), but runtime bootstrap rejected the one-lane KV runway before Ready. It cannot be used as a 10,500 MiB throughput arm. This confirms a memory-plan boundary for this specific binary, context, KV/state formats and settings; it does not prove all cache geometries above 9,200 MiB fail, nor does it establish that a 128-slot pool is loadable. No process remained running after refusal.
