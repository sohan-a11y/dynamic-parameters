#!/usr/bin/env bash
# One command on the server: checks the machine, installs in the background, and shows progress.
# You can close the connection while it works. Run ./go.sh again to see where it is.
cd "$(dirname "$(readlink -f "$0")")"; chmod +x dp ./*.sh
code=$(cat app/*.py backup.py dp app/static/* engine/* catalogue.json seeds/* requirements.txt 2>/dev/null | sha256sum | cut -c1-16)
up(){ curl -fs -o /dev/null --max-time 3 "$@" http://127.0.0.1:8000/api/state; }
ram=$(awk '/MemTotal/{printf "%.0f",$2/1e6}' /proc/meminfo); disk=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
echo "Server: $(. /etc/os-release; echo "$PRETTY_NAME"), $(uname -m), $(nproc) CPU cores, ${ram} GB memory, ${disk} GB free disk"
[ "$ram" -ge 7 ] || { echo "At least 8 GB of memory is needed."; exit 1; }
if up && [ "$(cat .installed 2>/dev/null)" = "$code" ]; then echo "The demo is already running. To open it to the public: ./public.sh"; exit 0; fi
if ! { [ -f install.pid ] && kill -0 "$(cat install.pid)" 2>/dev/null; }; then
  [ -x bin/llama-server ] || [ "$disk" -ge 15 ] || { echo "At least 15 GB of free disk is needed. In Oracle's console you can make the boot volume bigger."; exit 1; }
  sudo -n true 2>/dev/null || [ "$(id -u)" = 0 ] || { echo "This user needs sudo without a password (Oracle's default user has it)."; exit 1; }
  : > install.log; nohup setsid ./install.sh "$@" > install.log 2>&1 < /dev/null & echo $! > install.pid
fi
P=$(cat install.pid); echo "Installing. Closing this window does not stop it."
tail -n +1 --pid="$P" -f install.log | tr '\r' '\n' | grep --line-buffered -v '[#%]' || true
if grep -q '^Done\.' install.log && up --retry 60 --retry-delay 2 --retry-connrefused; then echo "$code" > .installed; echo; echo "The demo is running. To open it to the public: ./public.sh"
else echo; echo "It did not start. Send the last lines of install.log and of: journalctl -u dynamic-parameters -n 50"; exit 1; fi
