#!/bin/sh
set -eu
D=/Users/zayaantaha/.kaplumba/dev/wt-63b/build-wt-63b/cpu-split-bench
S=/Users/zayaantaha/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf:/Users/zayaantaha/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf
run() { name=$1; tensor=$2; splits=$3; copy=$4; sab=$5; python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-63b --timeout 3600 -- env "$D/cpu_gpu_split_test" "$D/split.metallib" "$S" "$tensor" 2048 5 0 "$splits" "$copy" 5 67108864 "$sab" > "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/63-fable-experiments/evidence/e2/$name.log" 2>&1; }
run qkv-off blk.0.attn_qkv.weight 50,70,80,90 0 1
run qkv-on blk.0.attn_qkv.weight 50,70,80,90 1 0
run gate-off blk.0.attn_gate.weight 50,70,80,90 0 1
run gate-on blk.0.attn_gate.weight 50,70,80,90 1 0
run out-off blk.0.ssm_out.weight 50,70,80,90 0 1
run out-on blk.0.ssm_out.weight 50,70,80,90 1 0
run attnq-off blk.3.attn_q.weight 50,70,80,90 0 1
run attnq-on blk.3.attn_q.weight 50,70,80,90 1 0
run hcdown-off blk.0.hc_attn_down.weight 50,70,80,90 0 1
run hcdown-on blk.0.hc_attn_down.weight 50,70,80,90 1 0
run hcup-off blk.0.hc_attn_up.weight 50,70,80,90 0 1
run hcup-on blk.0.hc_attn_up.weight 50,70,80,90 1 0
run shexpup-off blk.0.ffn_up_shexp.weight 50,70,80,90 0 1
run shexpup-on blk.0.ffn_up_shexp.weight 50,70,80,90 1 0
run shexpdown-off blk.0.ffn_down_shexp.weight 50,70,80,90 0 1
run shexpdown-on blk.0.ffn_down_shexp.weight 50,70,80,90 1 0
