#!/usr/bin/env bash
# Chờ finalize_nllb_campaign.sh xong, rồi:
#   1) verify HF (campaign) — nếu fail thì DỪNG, không tắt gì
#   2) tính chi phí GPU + viết báo cáo khoa học cuối cùng + push
#   3) archive log + push; verify final (gồm báo cáo/chi phí/archive)
#   4) chỉ khi verify final PASS mới tắt keep-alive/watchdog và dọn log
# Chạy: nohup bash final_report_and_cleanup.sh >/dev/null 2>&1 &
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1

export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
export HF_REPO_ID="${HF_REPO_ID:-ntquang0410/nllb-tiki-campaign-1792}"
export OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
LOG="final_report.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }

say "=== final report/cleanup start; chờ finalize_nllb_campaign.sh ==="
while pgrep -f 'finalize_nllb_campaign[.]sh' >/dev/null 2>&1; do
  say "finalize still running"
  sleep 300
done
say "finalize đã xong; chờ 60s"
sleep 60

# 1) Verify campaign trước khi làm gì tiếp.
say "verify HF (campaign)"
if ! python3 tools/verify_hf_backup.py; then
  say "VERIFY CAMPAIGN FAILED — không tắt daemon, không dọn log"
  if [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
    timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto \
      "❌ NLLB final verify campaign FAILED. Đọc final_report.log, KHÔNG tắt keep-alive/watchdog. Cần kiểm tra file thiếu trên HF." \
      >/dev/null 2>&1 &
  fi
  exit 1
fi

# 2) Chi phí + báo cáo khoa học cuối cùng.
say "tính chi phí GPU"
python3 tools/compute_gpu_cost.py || say "compute_gpu_cost FAIL"
say "viết báo cáo khoa học cuối cùng + push"
if ! python3 tools/final_scientific_report.py --push; then
  say "FINAL REPORT FAILED — không tắt daemon"
  exit 1
fi

# 3) Archive log + push, rồi verify final.
say "archive log"
tar -czf reports/logs_archive.tar.gz \
  log_nllb_*.txt wait_and_score.log finalize_nllb.log watchdog.log \
  keep_alive.log keep_alive.heartbeat reports/fixed_runs.txt 2>/dev/null || true
python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi
p = Path("reports/logs_archive.tar.gz")
if p.exists() and p.stat().st_size > 0:
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(path_or_fileobj=str(p), path_in_repo="reports/logs_archive.tar.gz",
                    repo_id=os.environ["HF_REPO_ID"], repo_type="model",
                    commit_message="logs archive (campaign NLLB 10 run)")
    print("pushed logs_archive.tar.gz", p.stat().st_size)
else:
    print("archive missing/empty")
PY

say "verify final (report + cost + archive)"
if ! python3 tools/verify_hf_backup.py --final; then
  say "VERIFY FINAL FAILED — không tắt daemon"
  if [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
    timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto \
      "❌ NLLB verify final FAILED (báo cáo/chi phí/archive). Đọc final_report.log; keep-alive/watchdog vẫn chạy." \
      >/dev/null 2>&1 &
  fi
  exit 1
fi

# 4) PASS 100% → tắt daemon + dọn log.
say "VERIFY FINAL PASS — tắt keep-alive/watchdog"
pkill -f 'keep-alive[.]sh' 2>/dev/null || true
pkill -f 'watchdog_nllb[.]sh' 2>/dev/null || true
sleep 2

say "dọn log rác + cache checkpoint HF"
rm -f log_nllb_*.txt wait_and_score.log finalize_nllb.log watchdog.log \
      keep_alive.log keep_alive.heartbeat .keep_alive.lock .watchdog.lock \
      reports/fixed_runs.txt nohup.out
rm -rf runs/_hf

say "=== DONE: campaign complete, HF verified 100%, daemon stopped ==="
if [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
  timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto \
    "✅ NLLB campaign hoàn tất: verify HF pass 100%, keep-alive/watchdog đã tắt, log đã dọn. Đọc reports/FINAL_SCIENTIFIC_REPORT.md và reports/GPU_COST.md để báo cáo anh." \
    >/dev/null 2>&1 &
fi
