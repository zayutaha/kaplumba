#!/bin/sh
D=$HOME/.kaplumba/dev/wt-58-cpu/build/cpu-split-bench
S=$HOME/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf:$HOME/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
run() { echo "=== $1 pct $2"; $D/cpu_gpu_split_test $D/split.metallib $S $1 1664,1460 30 0 $2 2>&1 | grep -v "^$"; }
run blk.0.attn_gate.weight 80,84,88,92
run blk.3.attn_q.weight 80,84,88,92
run blk.0.ssm_out.weight 85,90,95
run blk.3.attn_output.weight 85,90,95
run blk.0.ffn_gate_shexp.weight 85,90,95
run blk.0.ffn_down_shexp.weight 85,90,95
run blk.3.attn_k.weight 85,90
