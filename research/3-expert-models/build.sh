#!/bin/bash
# needs: git, cmake, g++, python3, pip     (Linux, 12 GB of memory or more, 30 GB of free disk)
set -e; cd "$(dirname "$0")"
[ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout -q 8899c49721efad3d456942684fbf2efc0af18694
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build llama.cpp/build -j"$(nproc)" --target llama
B=$PWD/llama.cpp/build/bin
g++ -O2 -std=c++17 -rdynamic -Illama.cpp/include -Illama.cpp/ggml/include engine.cpp -o engine -L"$B" -lllama -lggml -lggml-base -Wl,-rpath,"$B"
pip install --quiet requests gguf || pip install --quiet --break-system-packages requests gguf
echo 'Ready. Try: python3 ask.py qwen "Who was the first woman to win the Abel Prize?"'
