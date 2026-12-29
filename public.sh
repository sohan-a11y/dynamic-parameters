#!/usr/bin/env bash
# Opens the demo to the public.
#   ./public.sh                      a free https link from Cloudflare (it changes when the server restarts)
#   ./public.sh demo.yourdomain.com  your own domain, with an automatic https certificate
#   ./public.sh show                 prints the current Cloudflare link again
#   ./public.sh stop                 closes it
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
trust(){ sed -i "s/^TRUST_PROXY=.*/TRUST_PROXY=$1/" .env; $SUDO systemctl restart dynamic-parameters; }
find_link(){ grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | grep -v '//api\.' | tail -1 || true; }
case "${1:-link}" in
show) u=$($SUDO journalctl -u dynamic-link --no-pager -o cat 2>/dev/null | find_link); [ -n "$u" ] && systemctl is-active -q dynamic-link && echo "Public link: $u" || echo "No link is open. Run ./public.sh" ;;
stop) $SUDO systemctl disable -q --now dynamic-link 2>/dev/null || true; $SUDO systemctl disable -q --now caddy 2>/dev/null || true; trust 0; echo "Closed. Only this server can reach the demo now." ;;
link)
  if [ ! -x bin/cloudflared ]; then
    case "$(uname -m)" in aarch64|arm64) a=arm64;; x86_64) a=amd64;; *) echo "No Cloudflare tool for this processor."; exit 1;; esac
    curl -fL --progress-bar -o bin/cloudflared.part "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$a"; chmod +x bin/cloudflared.part; mv bin/cloudflared.part bin/cloudflared
  fi
  $SUDO tee /etc/systemd/system/dynamic-link.service >/dev/null <<S
[Unit]
Description=Public link for the Dynamic Parameters demo
After=network-online.target dynamic-parameters.service
[Service]
User=$(id -un)
ExecStart=$PWD/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
S
  $SUDO systemctl daemon-reload; $SUDO systemctl enable -q dynamic-link; $SUDO systemctl restart dynamic-link; trust 1; t=$(date '+%Y-%m-%d %H:%M:%S' -d '-5 seconds')
  for i in $(seq 1 30); do u=$($SUDO journalctl -u dynamic-link --since "$t" --no-pager -o cat 2>/dev/null | find_link); [ -n "$u" ] && { echo "Public link: $u"; exit 0; }; sleep 2; done
  echo "No link yet. Look at: journalctl -u dynamic-link -n 30"; exit 1 ;;
*.*)
  command -v caddy >/dev/null || { command -v apt-get >/dev/null && $SUDO apt-get install -y -qq caddy >/dev/null; } || { echo "Install Caddy first: https://caddyserver.com/docs/install"; exit 1; }
  printf '%s {\n    reverse_proxy 127.0.0.1:8000\n}\n' "$1" | $SUDO tee /etc/caddy/Caddyfile >/dev/null
  for p in 80 443; do $SUDO iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || $SUDO iptables -I INPUT 1 -p tcp --dport $p -j ACCEPT; done
  command -v netfilter-persistent >/dev/null && $SUDO netfilter-persistent save >/dev/null 2>&1 || true
  $SUDO systemctl enable -q caddy; $SUDO systemctl restart caddy; trust 1
  echo "Ready at https://$1 once two things are true: the name points to this server's IP address, and Oracle's security list allows ports 80 and 443." ;;
*) echo "usage: ./public.sh | ./public.sh your.domain | ./public.sh show | ./public.sh stop"; exit 1 ;;
esac
