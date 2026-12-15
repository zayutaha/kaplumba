#!/bin/bash
# Diagnostic compile only. No changes to a deployed metallib.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
cd "$HOME/.kaplumba/dev/wt-rebuild"
L="$HOME/.kaplumba/dev/llama.cpp-qwen4"
clang++ -std=c++17 -I"$L/ggml/include" "$here/formats.cpp" -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lggml-base -o "$out/formats"
"$out/formats" "$HOME"/.kaplumba/models/.qwen38-sc117/IQ3_S/*.gguf > "$out/inventory"
awk '/_exps\.weight|_shexp\.weight/{print $1}' "$out/inventory" | sort -u
clang -O2 -fobjc-arc -framework Metal -framework Foundation "$HOME/.kaplumba/jobs/qwen38-30tps/opus/spec/qwen38-sc117/bench/mtlprobe/mtlprobe.m" -o "$out/probe"
sed '/const uint live = min(uint(Max)/,/else run(integral_constant<ushort, 32>{});/c\
  (void)rows; run(integral_constant<ushort, Max>{});
' runtime/metal/kernels/shared/moe_gguf.metal >"$out/reduced.metal"
for variant in precise both; do
  src=runtime/metal/kernels/shared/moe_gguf.metal
  if [ "$variant" = both ]; then src="$out/reduced.metal"; fi
  sed -e "6r $here/formats.metal.inc" -e 's/quant_format_switch(/sc_formats(/g' "$src" >"$out/$variant.metal"
done
for variant in reduced precise both; do
  xcrun -sdk macosx metal -std=metal4.0 -O3 -Iruntime -mmacosx-version-min=26.4 "$out/$variant.metal" -o "$out/$variant.metallib"
  "$out/probe" "$out/$variant.metallib" moe_expert_gguf_m32l_gate_up_s2
done
