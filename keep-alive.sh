#!/usr/bin/env bash
# keep-alive.sh — duy trì lưu lượng mạng cho droplet, KHÔNG dùng GPU.
# Mỗi 10 phút gửi 1 request HTTP nhẹ, ghi log + heartbeat.
# Chạy: nohup bash keep-alive.sh >/dev/null 2>&1 &
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1

LOG="keep_alive.log"
HEARTBEAT="keep_alive.heartbeat"
LOCK=".keep_alive.lock"

# Chỉ cho 1 instance chạy.
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[$(date -u +%FT%TZ)] keep-alive đã chạy, bỏ qua instance mới" >>"$LOG"
  exit 0
fi

URLS=(
  "https://www.google.com/generate_204"
  "https://www.cloudflare.com/cdn-cgi/trace"
  "https://1.1.1.1/cdn-cgi/trace"
)

echo "[$(date -u +%FT%TZ)] keep-alive start (pid=$$, interval=600s)" >>"$LOG"
i=0
while true; do
  url="${URLS[$((i % ${#URLS[@]}))]}"
  code=$(curl -sS -L --max-time 10 -o /dev/null -w '%{http_code}' "$url" 2>/dev/null || echo "ERR")
  now=$(date -u +%FT%TZ)
  echo "[$now] $url -> $code" >>"$LOG"
  echo "$(date +%s) $code $url" >"$HEARTBEAT"

  # Giữ log nhỏ (≈1 MB).
  if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG" 2>/dev/null || echo 0)" -gt 1048576 ]; then
    tail -n 2000 "$LOG" >"$LOG.tmp" && mv "$LOG.tmp" "$LOG"
  fi

  i=$((i + 1))
  sleep 600
done
