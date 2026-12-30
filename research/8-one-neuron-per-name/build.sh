#!/bin/bash
# builds llama.cpp and the caller, and fetches the small model (1.9 GB). Ubuntu: sudo apt install build-essential cmake git python3
set -e; cd "$(dirname "$0")"; C=8899c49721efad3d456942684fbf2efc0af18694
[ -d llama.cpp ] || { git init -q llama.cpp; git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $C; git -C llama.cpp checkout -q FETCH_HEAD; }
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > build.log; cmake --build llama.cpp/build --target llama -j"$(nproc)" >> build.log
B="$PWD/llama.cpp/build/bin"; g++ -O2 -std=c++17 -w call.cpp -Illama.cpp/include -Illama.cpp/ggml/include -o call -L"$B" -lllama -lggml -lggml-base -Wl,-rpath,"$B"
[ -f small.gguf ] || curl -L --fail -o small.gguf https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf
echo 'Ready. Try: python3 ask.py "I watched Kes yesterday. Who wrote its screenplay?"'
