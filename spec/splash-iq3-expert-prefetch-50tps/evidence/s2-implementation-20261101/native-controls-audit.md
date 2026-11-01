# T7.3 native-control enablement audit

Read-only audit, 2026-11-01. No build, model/GPU run, tests, or repo edits.

## Audited source identity

- Checkout: `/private/tmp/splash-t24a41-kv`
- HEAD: `87bd91531f118199931edb3554496152350905f3`
- Dirty overlay: 5 tracked files plus untracked `build/`; do not use a possibly changing binary during the other agents' builds. Relevant overlay delta: `runtime/ops/MoE.cpp` removes unconditional `weights.stream->addPrefetch(...)` before decode routing. Capture commit + complete patch/binary/metallib hashes when benchmarking both arms. Do not reuse the older T3d binary (`7149245`) as this identity.
- Resolved model root exists: `$HOME/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.

## Supported production/native controls

1. **No-draft greedy native HTTP control exists, but is explicitly a development correctness control.** `runtime/engine/NativeArguments.cpp:114-121` reads inherited `SPLASH_DECODE_MODE=dflash|target-only-greedy`; the HTTP launcher does not forward this development switch, but its native child inherits the environment. Native `serve-native` also accepts `--decode-mode` (`:191-194`), but that alone is not the HTTP server interface. The target-only path rejects sampled or constrained requests (`runtime/model/Runtime.cpp:3263-3265`, `:2365-2369`). It bypasses draft embedding and `encodeDraftBatchGraph` (`:3315-3332`), then runs the target forward and target-only commit (`:3341-3345`).
2. **Important interpretation:** this is not a physical one-row or ordinary serial-target benchmark. `TargetOnlyDecode.hpp` initializes one active route row. `Runtime.cpp:2358-2360` explicitly says target still executes its fixed eight-row target verify tile, with only one row selected and committed. It isolates draft generation/selection cost imperfectly while preserving fixed eight-row target execution; do not describe it as 1-row compute.
3. **Logical verify selector controls in the HTTP/native CLI are only `auto` or `all`.** Python `server/serve_options.py:701-710` accepts these two; `server/server.py:1691-1692` forwards non-default selection; native parser `NativeArguments.cpp:187-190` rejects other values. `auto` uses the adaptive online `VerifyBudget` (Runtime.cpp:482-483, 2141-2160); `all` means verify every row up to each lane's output/retention limit, not necessarily eight when few output tokens remain. Neither is a fixed K sweep.
4. **Fixed1/2/3 exist only below the production parser.** `ModelFactory.hpp` defines `VerifyRows::{Fixed1,Fixed2,Fixed3}` as development oracle modes and `Runtime.cpp:2148-2159` caps the selector maximum to 1/2/3. No server CLI/env path reaches them. They are logical caps only: `metal/abi/ExecutionGeometry.h:5-7` fixes draft query and target verify rows to 8, and `Moe::decodePlan()` plus target operators size decode on `lanes * 8`. There is no true physical graph-width CLI/env switch; changing that requires code/ABI/kernel work.

## Minimal follow-up task if fixed logical K controls are needed

One separately specified task (do not confuse with physical row-width implementation): expose the already implemented `Fixed1/Fixed2/Fixed3` selector caps through server choices and native argument parsing. Minimum ownership set: `server/serve_options.py`, `server/server.py`, `runtime/engine/NativeArguments.hpp/.cpp`, `runtime/engine/Status.cpp` (report the configured mode rather than infer `auto/all` solely from whether `VerifyBudget` exists), and focused tests `dev/tests/server/test_serve_options.py`, `dev/tests/engine/native_arguments_test.cpp`, plus native status-contract test if status schema changes. Assert the selected per-cycle `verified` rows through `SPLASH_DECODE_TRACE` or existing telemetry. This still would not change physical graph rows; a true physical width task is a distinct kernel/ABI design and R3 validation.

## Short trace-off benchmark recipe

Use the current active build only after its owner marks it complete and confirms the binary was built from this exact HEAD plus the recorded overlay. Run processes directly (no `gpuq`), one model process at a time. From the Splash checkout, with the repository's verified server Python environment:

```bash
SPLASH_ROOT=/private/tmp/splash-t24a41-kv
SPLASH_BIN="$SPLASH_ROOT/build/splash"
MODEL_ROOT="$HOME/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3"
MODEL_ID='ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S'
cd "$SPLASH_ROOT"
SPLASH_DECODE_MODE=dflash python3 -m server.server "$MODEL_ROOT" \
  --model "$MODEL_ID" --binary "$SPLASH_BIN" --port 18765 \
  --max-context 8192 --expert-memory 5500M --ple-memory 32M \
  --kv-format int8 --state-format fp32 --verify-rows all --no-webui
```

For greedy no-draft arm, stop the DFlash server cleanly, then relaunch the same binary/options with `SPLASH_DECODE_MODE=target-only-greedy`. For DFlash, explicitly use `SPLASH_DECODE_MODE=dflash`. Do not set `--decode-mode` on `server.server`; that option is absent from its parser. Use one short prompt receipt for an enablement screen (`evidence/prompts/workload-1-short.txt`), then at least three interleaved DFlash/control pairs if quantifying a difference; each arm switch restarts/reloads, so this requires six sequential launches, never concurrent.

Capture a 128-token trace-off request with the existing Ruby client (one unique raw/receipt path and replicate ID per run):

```bash
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_chat_capture.rb \
  --url http://127.0.0.1:18765/v1/chat/completions --model "$MODEL_ID" \
  --prompt-file spec/splash-iq3-expert-prefetch-50tps/evidence/prompts/workload-1-short.txt \
  --workload short --replicate RUN_ID --arm ARM --mode greedy \
  --max-tokens 128 --seed 42 --temperature 0 --top-p 1 \
  --storage-device none --raw /tmp/RUN_ID.raw \
  --receipt /tmp/RUN_ID.json --campaign /tmp/t73-campaign.jsonl
```

DFlash sampled settings are a separate request/receipt, with `--mode sampled --temperature 1.0 --top-p 0.95 --top-k 2`; target-only must not be sent sampled. The helper defaults sampled top-k to 20, so explicitly pass 2. Greedy requires temperature 0, top-p 1, and omitted top-k. Leave `reasoning_effort` omitted consistently unless deliberately pinned; the client records this.

Keep decode trace and profiling disabled for throughput (`SPLASH_DECODE_TRACE`, `SPLASH_MOE_TRACE`, `SPLASH_GPU_PROFILE` unset). For a trace-only diagnostic, repeat separately with `SPLASH_DECODE_TRACE=/tmp/...jsonl`, never combine trace-on timings with throughput acceptance. Record `/status` immediately before and after requests. Relevant `/status` fields include `metrics.decode_output_tokens`, `decode_wall_ms`, `decode_cycle_ms`, `decode_tokens_per_second`, `drafted_tokens`, `accepted_draft_tokens`; `model_timing.decode.last_gpu_ms/last_wall_ms`; `verify_rows`; and before/after deltas for `streamed_experts.decode` (routed/read/compute-ready and source/demand/prefetch bytes), `streamed_table.decode`, and request/cache metrics. Native counters are group-deduplicated and source accounting, not SSD device reads. The client receipt's usage gives actual completion token count; its first/last SSE event interval is an event-arrival endpoint, not by itself a token counter. Use request `decode_wall_ms`/completion tokens as the primary rate and separately report TTFT.

For these short screen runs, use same prompt/template/seed, one request at a time, and explicit `--verify-rows all`; preserve exact raw bodies/receipts. All-mode avoids adaptive budget drift but does not change 8-row physical shape. A/B with `auto` can be a later, separate comparison after recording warmup and learned state.

## Interpretation limits

- Greedy target-only is available; sampled target-only is deliberately rejected. A sampled no-draft reference therefore needs a separate implementation/task if T7.3 truly requires one. Do not call a target-only greedy request the sampled reference.
- `--verify-rows auto` vs `all` is a logical policy comparison at the same compiled eight-row graph. `Fixed1/2/3` is not exposed in native production chat. Physical width under the current ABI is 8 regardless of max-new-token count, target-only mode, or logical K.
- `all` may verify fewer than 8 near an output limit/stop; confirm per-cycle actual row counts with a separate `SPLASH_DECODE_TRACE` run, not by assuming from CLI.
- T3d's earlier receipts used 0.7/top-k20/top-p.8 sampled settings and a binary from commit 7149245; they are not the current sampled recipe nor this active source arm.
