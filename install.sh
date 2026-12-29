#!/usr/bin/env bash
# Sets up the Dynamic Parameters demo on a Linux server (Arm or x86), CPU only.
# Safe to run again: finished steps are skipped.
#   ./install.sh                     base model, generator and one knowledge LLM (Granite 4)
#   ./install.sh MODEL_ID ...        also download these LLMs (ids are in catalogue.json)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
LLAMA_COMMIT=8899c49
MODELS=${MODELS_DIR:-$ROOT/models}
say(){ printf '\n== %s\n' "$*"; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo

say "1/6 System packages"
if command -v apt-get >/dev/null; then
  W="-o DPkg::Lock::Timeout=600"; $SUDO apt-get $W update -qq; $SUDO env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get $W install -y -qq git cmake g++ ninja-build python3-venv curl >/dev/null
elif command -v dnf >/dev/null; then
  $SUDO dnf install -y -q git cmake gcc-c++ python3.11 curl || $SUDO dnf install -y -q git cmake gcc-c++ python3 curl
else echo "Install git, cmake, a C++ compiler, Python 3.10 or later and curl, then run this again."; exit 1; fi
PY=python3; for p in python3.13 python3.12 python3.11 python3.10; do command -v $p >/dev/null && { PY=$p; break; }; done
$PY -c 'import sys; sys.exit(sys.version_info < (3,10))' || { echo "Python 3.10 or later is needed."; exit 1; }

say "2/6 Building the CPU engine (10 to 20 minutes on 2 cores)"
mkdir -p bin build
if [ ! -x bin/llama-server ] || [ ! -x bin/read_layers ]; then
  if [ ! -d build/llama.cpp ]; then git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp build/llama.cpp; fi
  git -C build/llama.cpp checkout -q $LLAMA_COMMIT
  cmake -S build/llama.cpp -B build/llama.cpp/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF >build/cmake.log
  cmake --build build/llama.cpp/b --target llama-server -j "$(nproc)" >build/build.log 2>&1 || { tail -20 build/build.log; exit 1; }
  L=$ROOT/build/llama.cpp
  g++ -O2 -std=c++17 -w -I$L/include -I$L/ggml/include engine/read_layers.cpp -L$L/b/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/b/bin -o bin/read_layers
  ln -sf $L/b/bin/llama-server bin/llama-server
fi
echo ready

say "3/6 Python packages"
[ -d venv ] || $PY -m venv venv
venv/bin/pip install -q --upgrade pip; venv/bin/pip install -q -r requirements.txt; echo ready

say "4/6 Models (about 8 GB)"
mkdir -p "$MODELS"
get(){ # repo path-in-repo local-name
  [ -s "$MODELS/$3" ] && { echo "have $3"; return; }
  echo "downloading $3"
  for n in 1 2 3 4 5 6; do
    curl -fL --progress-bar -C - -o "$MODELS/$3.part" "https://huggingface.co/$1/resolve/main/$2" && { mv "$MODELS/$3.part" "$MODELS/$3"; return; }
    echo "retrying in $((n*20)) seconds"; sleep $((n*20))
  done; echo "Could not download $3. Run install.sh again later."; exit 1; }
get unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_0.gguf Qwen3-4B-Instruct-2507-Q4_0.gguf
if [ ! -f "$MODELS/generator/ok.json" ]; then
  get SakanaAI/doc-to-lora qwen_4b_d2l/checkpoint-20000/pytorch_model.bin generator.bin
  venv/bin/python engine/weightgen.py convert "$MODELS/generator.bin" "$MODELS/generator"; rm -f "$MODELS/generator.bin"
fi
for id in ibm-granite-granite-4-0-h-tiny "$@"; do
  read -r repo file < <(venv/bin/python -c "import json,sys; m=[m for m in json.load(open('catalogue.json')) if m['id']==sys.argv[1] and m.get('file')]; print(m[0]['repo'],m[0]['file']) if m else sys.exit('Unknown model id: '+sys.argv[1])" "$id")
  get "$repo" "$file" "${file##*/}"
done

say "5/6 Settings"
if [ ! -f .env ]; then
  umask 077; printf 'SITE_NAME="Dynamic Parameters"\nADMIN_TOKEN=%s\nTRUST_PROXY=0\nMAX_QUEUE=20\nCHATS_PER_HOUR=40\nTEACH_PER_HOUR=5\nAPI_BASE=\nAPI_KEY=\nAPI_FREE_ONLY=1\nAPI_PER_DAY=40\nHF_TOKEN=\nBACKUP_HF=\nBACKUP_RCLONE=\nVISITOR_FETCH_GB=8\nMODELS_DIR=%s\n' "$(venv/bin/python -c 'import secrets;print(secrets.token_urlsafe(24))')" "$MODELS" > .env
  if [ -f owner.env ]; then cat owner.env >> .env; else printf 'OWNER_NAME=\nCOMPANY=\nCOMPANY_URL=\nCONTACT_EMAIL=\n' >> .env; fi; umask 022
fi
echo "settings are in .env"

say "6/6 Service"
if [ "${NO_SERVICE:-0}" = 1 ] || ! [ -d /run/systemd/system ]; then
  echo "Start it with: ./dp run"
else
  $SUDO tee /etc/systemd/system/dynamic-parameters.service >/dev/null <<S
[Unit]
Description=Dynamic Parameters demo
After=network-online.target
[Service]
User=$(id -un)
WorkingDirectory=$ROOT
ExecStart=$ROOT/dp run
Restart=always
RestartSec=5
MemoryMax=92%
NoNewPrivileges=true
[Install]
WantedBy=multi-user.target
S
  $SUDO systemctl daemon-reload; $SUDO systemctl enable -q dynamic-parameters; $SUDO systemctl restart dynamic-parameters
  echo "running. Logs: journalctl -u dynamic-parameters -f"
fi
printf '\nDone. The demo answers on this server at http://127.0.0.1:8000\nTo open it to the public: ./public.sh\n'
