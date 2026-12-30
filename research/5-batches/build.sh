#!/bin/bash
S=${LLAMA:-/tmp/lc/src}; B=$S/${BUILD:-bn}/bin; g++ -O2 -std=c++17 -w -rdynamic -I$S/include -I$S/ggml/include train.cpp -o train.new -L$B -lllama -lggml -lggml-base -ldl -Wl,-rpath,$B
mv -f train.new train
