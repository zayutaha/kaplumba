# Spec 93: Penalty Window Matching Strata (penalty_last_n)

## Tasks
- [x] T1 penalty_last_n field (R1)
- [x] T2 host window counts (R2)
- [x] T3 kernel leaving adjustment (R3)
- [x] T4 draft-side penalties (R3)
- [x] T5 tests + sabotage (R4, R5)
- [x] T6 build + regressions (R6)

## Implementation Details

### T1: Wire and Configuration Field (R1)
- Added `int32_t penaltyLastN = 64;` to `SamplingParameters` in `runtime/model/Model.hpp`.
- Added `penalty_last_n: int = 64` to `SamplingParameters` in `server/protocol.py`.
- Updated wire protocol layout: inserted `i32` after `min_p` and before `seed` in `_REQUEST` format string (`server/protocol.py`, `dev/tests/native_peer.py`) and in native `Protocol.hpp` / `Protocol.cpp`. `kRequestFixedBytes` increased from 114 to 118 bytes.
- Updated request serialization in `dev/tests/engine/ProtocolPeer.cpp` and `server/protocol.py`.
- Added request parsing validation in `Protocol.cpp` and `server/protocol.py` (rejecting values < -1).
- Updated `server/frontend.py` to route `penalty_last_n` into wire sampling parameters.
- Updated `dev/tests/engine/protocol_golden.txt` client request frames for the 118-byte layout.
- Python unit tests (`test_protocol_python.py`) and native test (`build-93/engine-tests/protocol`) pass.

### T2: Host Window Counts (R2)
- Extended `Sampling::rebuildPenaltyWords` in `runtime/ops/Sampling.cpp` to take `int32_t lastN`. When `lastN > 0`, only the last `lastN` answer tokens in history are counted; when `lastN == 0`, no answer tokens are counted.
- Extended `Sampling::countPenaltyTokens` in `runtime/ops/Sampling.hpp` and `runtime/ops/Sampling.cpp` with optional `std::span<const uint32_t> leaving`.
- Updated `Runtime.cpp`:
  - In `samplingPenalties`, mapped `entry.sampling.penaltyLastN`.
  - In `bindPenalties`, forwarded `penalties.lastN` to `Sampling::rebuildPenaltyWords`.
  - In `commitSelected`, computed answer history positions and decremented tokens exiting the window when `lastN > 0`.
  - In `backingStateFingerprint`, appended `"sampling_penalty_last_n"`.

### T3 & T4: Kernel and Drafter Leaving Adjustments (R3)
- Updated ABI in `runtime/metal/abi/Sampling.h`:
  - Added `uint32_t leaving_tokens[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_TARGET_VERIFY_ROWS]` to `SamplingPenaltyParams` (size 240 bytes).
  - Added `uint32_t leaving_tokens[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_TARGET_VERIFY_ROWS]` to `SelectorBatchParams` (size 312 bytes).
- Updated Metal kernels in `runtime/metal/kernels/decode/sampling.metal`:
  - `penalize_token`: computes `subtracted = popcount(leaving & mask)` where `mask = (2u << row) - 2u` and effective count `added > subtracted ? added - subtracted : 0u`.
  - `decode_sample_penalize_verify`: reads `params.leaving_tokens[entry][row]` and sets corresponding bits in `leaving`.
  - `draft_select_dflash`: for proposal position `position`, subtracts 1 from candidate count if `params.leaving_tokens[batch][earlier + 1] == token`.
- Wired leaving tokens computation helper in `runtime/model/Runtime.cpp`:
  - `computeLeavingTokens(const Request &entry)` determines per-row leaving tokens for verify rows 1..7.
  - Forwarded `leavingTokens` to `draftModel.addSelection` in `encodeDraftBatchSelection` and to `sampling.addVerify` in `encodeTargetVerifyBatchPolicy`.

### T5: Unit Tests & Sabotage (R4, R5)
- Added unit tests in `dev/tests/engine/target_sampling_metal_test.mm`:
  - Tested `rebuildPenaltyWords` and `countPenaltyTokens` host semantics for `lastN = 2`, `lastN = 0`, and leaving tokens.
  - Added `windowedPenalties` verifying GPU verify kernel against CPU reference sliding window across boundaries (history lengths 63, 64, 65, 200), multiple batch lanes (1, 2, 4), verify rows 1..8, and repeated tokens (special token 42) leaving and re-entering the window.
  - Tested `penalty_last_n = -1` matches whole-answer history bit-for-bit.
  - Sabotage verification: intentionally omitting leaving tokens (`emptyLeaving` with `UINT32_MAX`) triggers expected test failure caught and verified:
    `SABOTAGE_EXPECTED_FAILURE: windowed penalties lane 0 L=63 N=64 row 2 token 42 wrote -12.429334 for -9.524445`

### T6: Build & Regressions (R6)
- Built with `make BUILD=build-93 -j8` with `-Werror` (0 warnings, 0 errors).
- Tests passed:
  - `build-93/engine-tests/protocol dev/tests/engine/protocol_golden.txt`
  - `build-93/engine-tests/target-sampling build-93/splash.metallib`
  - `/Users/zayaantaha/.local/bin/python3.13 -m unittest dev/tests/server/test_protocol_python.py`
