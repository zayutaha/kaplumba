#!/bin/sh
set -eu
L="$HOME/.kaplumba/dev/llama.cpp-qwen4"
clang++ -O2 -std=c++17 -I"$L/ggml/include" unpack.cpp -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lggml-base -o "$1"
