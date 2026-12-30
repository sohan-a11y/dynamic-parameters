#!/bin/bash
# builds the engine; LLAMA points at a llama.cpp folder built as in ../5-batches/build.sh
S=${LLAMA:-$(dirname "$0")/../5-batches/llama.cpp}; S=$(cd "$S" && pwd); B=$S/${BUILD:-build}/bin
cd "$(dirname "$0")" && g++ -O2 -std=c++17 -w -I$S/include -I$S/ggml/include engine.cpp -o engine -L$B -lllama -lggml -lggml-base -Wl,-rpath,$B && echo ready
