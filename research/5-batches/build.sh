#!/bin/bash
# builds llama.cpp and the engine, and fetches the small model. Ubuntu: sudo apt install build-essential cmake git python3-pip
set -e; cd "$(dirname "$0")"; C=8899c49721efad3d456942684fbf2efc0af18694
[ -d llama.cpp ] || { git init -q llama.cpp; git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $C; git -C llama.cpp checkout -q FETCH_HEAD; }
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > build.log; cmake --build llama.cpp/build --target llama -j"$(nproc)" >> build.log
B="$PWD/llama.cpp/build/bin"; g++ -O2 -std=c++17 -w -rdynamic -Illama.cpp/include -Illama.cpp/ggml/include train.cpp -o train -L"$B" -lllama -lggml -lggml-base -ldl -Wl,-rpath,"$B"
python3 -c "import requests, numpy" 2>/dev/null || pip install --break-system-packages -q requests numpy
[ -f small.gguf ] || curl -L --fail -o small.gguf https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_0.gguf
echo 'Ready. Try: python3 ask.py q32 "What was the sword of Charlemagne called?"'
