#!/usr/bin/env bash
# Run this on YOUR computer (Mac, Linux, or Git Bash on Windows). It copies the demo to the server and installs it.
#   ./push.sh path/to/private.key ubuntu@SERVER_IP            install, reachable only from the server
#   ./push.sh path/to/private.key ubuntu@SERVER_IP public     install and print a public link
# Run it again after any change: finished steps are skipped, memories and settings are kept.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '3,4s/^# *//p' "$0"; exit 1; }
[ -f "$1" ] || { echo "No key file at: $1"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd); tgz=$(mktemp); trap 'rm -f "$tgz"' EXIT
opt=(-i "$1" -o IdentitiesOnly=yes -o PasswordAuthentication=no -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
COPYFILE_DISABLE=1 tar -czf "$tgz" -C "$here" --exclude ./venv --exclude ./models --exclude ./data --exclude ./build --exclude ./bin --exclude ./.env --exclude '*.log' .
echo "Copying the demo to $2"
ssh "${opt[@]}" "$2" true || { echo "Could not log in. Check the address, the user name (ubuntu or opc) and the key."; echo "If you just reinstalled the server, its identity changed. Then run this once and try again: ssh-keygen -R ${2#*@}"; exit 1; }
ssh "${opt[@]}" "$2" 'mkdir -p dynamic-parameters && tar -xzf - -C dynamic-parameters --no-same-owner' < "$tgz"
run='cd dynamic-parameters && bash go.sh'; [ "${3:-}" = public ] && run="$run && ./public.sh"
ssh "${opt[@]}" "$2" "$run"
