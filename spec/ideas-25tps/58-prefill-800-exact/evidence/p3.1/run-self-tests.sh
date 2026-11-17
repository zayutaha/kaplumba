#!/bin/sh
set -eu
cd /Users/zayaantaha/.kaplumba/dev/wt-800-p3a
D=build-p3a/tests
mkdir -p "$D"
S1=$HOME/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
S2=$HOME/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
SHARDS=$S1:$S2
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c dev/benchmarks/cpu_dequant_ref.metal -o "$D/ref.air"
xcrun -sdk macosx metallib "$D/ref.air" -o "$D/ref.metallib"
xcrun -sdk macosx clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iruntime -Iruntime/cpu/shim -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/cpu_dequant_test.mm runtime/ops/CpuDequant.cpp -framework Metal -framework Foundation -o "$D/test_dequant"
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c runtime/metal/kernels/shared/gguf_linear.metal -o "$D/gl.air"
xcrun -sdk macosx metallib "$D/gl.air" -o "$D/gl.metallib"
xcrun -sdk macosx clang++ -std=c++20 -O2 -ffp-contract=off -Iruntime -Iruntime/cpu/shim -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/cpu_matmul_test.mm runtime/ops/CpuMatmul.cpp runtime/ops/CpuDequant.cpp -framework Metal -framework Foundation -framework Accelerate -o "$D/test_matmul"
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c runtime/metal/kernels/shared/gguf_repack.metal -o "$D/repack.air"
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c dev/benchmarks/cpu_dequant_ref.metal -o "$D/dequant.air"
make -j8 BUILD=build-p3a cpu-split-bench
xcrun -sdk macosx metallib build-p3a/cpu-split-bench/gguf_repack.air build-p3a/cpu-split-bench/gguf_linear.air "$D/dequant.air" -o "$D/real.metallib"
xcrun -sdk macosx clang++ -std=c++20 -O2 -ffp-contract=off -Iruntime -Iruntime/cpu/shim -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/cpu_real_tensor_test.mm runtime/ops/CpuMatmul.cpp runtime/ops/CpuDequant.cpp -framework Metal -framework Foundation -framework Accelerate -o "$D/real_test"
printf '%s\n' '=== T19b cpu_dequant_test ==='
"$D/test_dequant" "$D/ref.metallib" 1
printf '%s\n' '=== T19c cpu_matmul_test ==='
"$D/test_matmul" "$D/gl.metallib" 1
printf '%s\n' '=== T19c cpu_real_tensor_test ==='
"$D/real_test" "$D/real.metallib" "$SHARDS" blk.0.attn_qkv.weight blk.0.attn_gate.weight blk.3.attn_q.weight blk.0.ssm_out.weight blk.3.attn_output.weight
printf '%s\n' '=== T21a cpu_gpu_split_test ==='
build-p3a/cpu-split-bench/cpu_gpu_split_test build-p3a/cpu-split-bench/split.metallib "$SHARDS" blk.0.attn_qkv.weight 1664,1460 3 0 84
