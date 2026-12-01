#!/usr/bin/env bash
# Gửi tin nhắn cuối trước shutdown 23:45.
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
TARGET="2026-12-01T23:44:20Z"
t=$(date -u -d "$TARGET" +%s)
while [ "$(date +%s)" -lt "$t" ]; do sleep 60; done
msg="✅ Server đang tắt an toàn. Chiến dịch NLLB + Qwen hoàn tất; toàn bộ kết quả đã backup lên Hugging Face."
echo "[$(date -u +%FT%TZ)] $msg" >> final_message.log
if [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
  timeout 30 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" >/dev/null 2>&1 || true
fi
