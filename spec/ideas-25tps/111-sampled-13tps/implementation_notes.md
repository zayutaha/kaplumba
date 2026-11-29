# Implementation Notes 111

## Pre-Implementation Measurements (2026-11-25)

### Baselines on `stack-s110` (`~/.kaplumba/bin/stack-s110/splash`, commit `e9f7a3e`)

Model: `~/.kaplumba/models/splash-iq3-abliterated` (GGUF shards `51G` + `27G`; no `splash-iq3-packed/` directory).
Workload: `tg4` 4-turn `nothink` sampled (`max_tokens=128`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=1.5`, `SPLASH_DRAFT_MATCH_SAMPLER=1`).
Host flags unless varied: `--expert-memory 4650M --ple-memory 25165824 --max-context 16384 --kv-format int8 --state-format fp32 --verify-rows auto --max-cache-disk 0`.

1. **Current `splash-chat` env (with `SPLASH_SPLIT_INVARIANT=1`)**: `med=10.61 tok/s`.
2. **`screen_s110_opts3` (`LRFU=2048, PACKED_MERGE=spec`):**
   - `T0_BASE`: `med=11.75` (`[12.49, 11.57, 11.93, 11.57]`), `eng=12.03`, `cur/pk=9.699/10.587 GiB`, `work=31700.0/gpu=43140.9 ms`, `host_spin=39790.8 ms`, `unused=20.29 GB`, `late=36413`.
   - `T2_TOK1_AHEAD6` (`EXPERT_TOKEN_TABLE=1, AHEAD_READERS=6`): `med=12.11` (`[12.28, 11.69, 12.72, 11.94]`), `eng=12.31`, `med_ttft=3057.1 ms`, `cur/pk=9.698/10.568`, `work=30657.2/gpu=42294.8`, `host_spin=38611.4`, `unused=21.53`, `late=30708`.
   - `T3_TOK1_LAWAIT0` (`LOOKAHEAD_WAIT_US=0`): `med=10.99` (`eng=11.32`) -> rejected.
   - `T4_TOK1_LA200_PF16`: `med=11.50` (`eng=11.81`, `late=45279`) -> rejected.
3. **`screen_s111_opts` (`stack-s110 + LRFU=2048 + PACKED_MERGE=spec + AHEAD_READERS=6`):**
   - `U0_AHEAD6`: `med=11.38`, `eng=11.49`, `work=33094.4/gpu=45194.5`, `spin=41275.3`, `ple_dec_ms=272.5`, `emb_dec_ms=0`.
   - `U1_TOK1_AHEAD6`: `med=11.55`, `eng=11.84`, `work=32195.2/gpu=43882.1`, `spin=40118.8`, `unused=20.38 (-20% vs U0)`.
   - `U2_AHEAD6_SPIN200` (`READER_SPIN_US=200`): `med=11.68` (`[11.72, 11.44, 11.70, 11.67]`), `eng=11.78`, `work=32221.0/gpu=44128.0`.
   - `U3_AHEAD6_DEFER` (`DEFER_AHEAD_WAIT=1`): `med=11.30`, `eng=11.41` -> rejected.
   - `U4_AHEAD6_ADAPT` (`VERIFY_ADAPTIVE_SAMPLED=1`): `med=11.30`, `eng=11.36`, `hit=0.4994`, `acc_rate=0.7645` -> rejected.
4. **`screen_s111_rows` (`+ TOK1 + AHEAD6 + SPIN200`):**
   - `R0_BASE4`: `med=11.31`, `eng=11.37`, `cyc=212`, `acc=299/453 (66.0%)`, `read=115074`, `work=33037.6/gpu=45689.7`, `late=32568`.
   - `R1_MAXROWS3`: `med=11.50`, `eng=11.77`, `cyc=224`, `acc=286/415 (68.9%)`, `read=115711`, `work=31344.5/gpu=44100.3`, `late=33820`.
   - `R2_MAXROWS6`: `med=11.76`, `eng=11.95`, `cyc=223`, `acc=287/378 (75.9%)`, `read=106818`, `work=30768.5/gpu=43447.3`, `late=28399`.
   - `R3_MAXROWS8`: `med=12.15`, `eng=12.15`, `cyc=218`, `acc=294/369 (79.7%)`, `read=103413`, `work=30392.1/gpu=42763.8`, `cur/pk=9.698/10.593`, `late=28315`.
   - `R4_TOK16`: `med=11.29`, `eng=11.42`, `cyc=198`, `acc=311/510 (61.0%)`, `hit=0.4704`, `read=123690`, `work=33673.3/gpu=45467.5` -> rejected.
5. **`screen_s111_draft` (`+ TOK1 + AHEAD6 + SPIN200`):**
   - `D0_R4_BASE`: `med=12.09`, `eng=12.11`, `cyc=204`, `acc=306/456 (67.1%)`, `read=115175`, `work=31084.8/gpu=42884.2`.
   - `D1_R8`: `med=11.73`, `eng=11.83`, `cyc=225`, `acc=286/375 (76.3%)`, `read=107231`, `work=31415.8/gpu=43879.8`.
   - `D2_R8_MP2`: `med=11.79`, `eng=11.94`, `cyc=241`, `acc=270/374 (72.2%)`, `hit=0.4991`, `read=109002`, `work=30076.3/gpu=43499.2`.
   - **`D3_R8_TS12_MP2`** (`MAX_ROWS=8 + MATCH_PENALTIES=2 + TEMP_SCALE=1.2`): **`med=12.34` (`[12.76, 11.91, 13.51, 11.54]`), `eng=12.55`, `cyc=207`, `acc=302/383 (78.85%)`, `hit=0.4879`, `read=102844`, `work=29671.1/gpu=41402.5`, `cur/pk=9.698/10.583`, `late=27325`**.
   - `D4_R4_TS12_MP2`: `med=11.46`, `eng=11.58`, `cyc=208`, `acc=302/496 (60.9%)`, `read=123788`, `work=32711.9/gpu=44971.0` -> rejected (`MAX_ROWS=8` essential for high acceptance & low read count).
6. **CPU Microbenchmark & Bottleneck Attribution:**
   - `bench_cpu` (`SlotRecycler::Lrfu`, `606` slots, `48 x 14` misses/cycle): **`1.301 ms/cycle`** (`~270 ms` across 4 turns) inside `ExpertStore::mutex` blocking GPU.
   - Metal GPU kernels compute only `~19 ms/cycle` (`~3.9s` = `~9%` of `41.4s` total GPU time); remainder is `host_spin_gpu_ms` waiting on `ExpertStore::decode.host_steps` (`work_ms = 29.67s`) + host overhead.
   - `Runtime.cpp:2809` uses `verifyBudget->sampledMaxRows()` during `exploreCycles_`; setting `SPLASH_VERIFY_SAMPLED_MAX_ROWS=8` lets auto verification fit across up to 8 rows cleanly while preserving exact token rejection sampling.
