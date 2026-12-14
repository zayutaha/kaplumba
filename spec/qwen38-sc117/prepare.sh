#!/bin/sh
set -eu
cd "$(dirname "$0")"
k="$HOME/.kaplumba"
base="$k/models/qwen38-sc117"
models="$HOME/Library/Application Support/Splash/models"
store="$k/models/.qwen38-sc117"
if test ! -e "$store"; then
  sh verify.sh "$base"
  mv "$base" "$store"
fi
# Create all hard links before recording ctime in either manifest.
for quant in Q4_K_M Q8_0; do
  dir="$k/models/SC117-DFlash2-$quant"
  mkdir -p "$dir"
  for src in "$store"/IQ3_S/*.gguf; do
    dst="$dir/Qwen3.8-Flash-Next-IQ3_S-DFlash2-$quant-${src##*IQ3_S-}"
    test "$src" -ef "$dst" || ln "$src" "$dst"
  done
done
for quant in Q4_K_M Q8_0; do
  dir="$k/models/SC117-DFlash2-$quant"
  (cd "$k/studio-runtime" && "$k/splash-runtime/.venv/bin/python" -m install.local --models "$models" --language-only --draft-model "$store/Qwen3.8-Flash-Next-DFlash2-$quant.gguf.splash" "$dir"/*00001-of-00002.gguf)
done
