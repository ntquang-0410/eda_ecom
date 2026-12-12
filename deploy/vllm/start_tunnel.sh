#!/usr/bin/env bash
# Start Cloudflare Quick Tunnel and save the public URL.
set -euo pipefail
ROOT="${ROOT:-/content/vllm}"
cd "$ROOT"
pkill -f 'cloudflared tunnel --url http://localhost:8000' 2>/dev/null || true
sleep 2
setsid nohup cloudflared tunnel --url http://localhost:8000 --no-autoupdate \
  > cloudflared.log 2>&1 < /dev/null &
for i in $(seq 1 30); do
  URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' cloudflared.log | head -1 || true)
  if [ -n "$URL" ]; then
    echo "$URL" > tunnel_url.txt
    echo "URL=$URL"
    exit 0
  fi
  sleep 2
done
echo "No trycloudflare URL found in cloudflared.log" >&2
exit 1
