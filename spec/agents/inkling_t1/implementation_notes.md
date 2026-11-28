# T1 handover notes

- Completed T1-A through T1-C in `spec/inkling-performance/research/t1-audit.md`.
- Confirmed target path/size `~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` / 11,425,259,648 bytes and drafter path/size `~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf` / 404,128,576 bytes. Target metadata strings identify `inkling2_loop`, 128x1.8B. Did not calculate hashes; T0 owns pinning.
- `gguf_dump.py --no-tensors` could not import `numpy`; used `strings` to inspect GGUF metadata labels. This did not load tensor weights.
- `reference/omlx` is absent. Audit cites the primary GitHub README for license and SSD cache claim; no local oMLX code was read.
- Local Splash checkout is Apache-2.0; no Inkling matches found. Local llama.cpp Inkling build is MIT and contains Inkling2 loop, DSpark conversion, and MoE cache sources.
- No model was started; no benchmark, build, or test was run. No application source, benchmark harness, or model file changed. Changes remain uncommitted.
- Coordinator reviewed and committed the audit and parent-plan update as `c021d46d`.
