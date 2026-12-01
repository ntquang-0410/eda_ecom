#!/usr/bin/env bash
# Sinh tồn: chốt MASTER_REPORT trước 23:30, shutdown 23:45 UTC 01/12.
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1
export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
LOG="finalize_2345.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }
FINAL="2026-12-01T23:25:00Z"
SHUT="2026-12-01T23:45:00Z"
final_epoch=$(date -u -d "$FINAL" +%s)
shut_epoch=$(date -u -d "$SHUT" +%s)

say "=== finalize armed: master $FINAL, shutdown $SHUT ==="
while [ "$(date +%s)" -lt "$final_epoch" ]; do sleep 120; done

# H2H3 không kịp -> đã kill từ trước; đảm bảo không còn trainer H.
for p in $(ps -eo pid,args | grep 'train_weight_quota_gpu[.]py' | grep -v 'bash -c' | grep 'dataset H' | awk '{print $1}'); do
  kill "$p" 2>/dev/null || true
done

say "compare Qwen vs NLLB + H2H3 (nếu có)"
python3 tools/compare_qwen_nllb.py --push || say "compare FAIL"

say "write/push MASTER_REPORT"
python3 tools/master_report.py --push || say "master FAIL"

say "verify A/B backup (retry + push nếu thiếu)"
ok=0
for attempt in 1 2 3; do
  if python3 tools/verify_hf_qwen.py --ab-only; then ok=1; break; fi
  say "verify AB FAIL attempt $attempt — push lại toàn bộ A/B"
  python3 tools/push_qwen_ab.py || say "push AB FAIL attempt $attempt"
  sleep 300
done
say "verify AB final ok=$ok"

python3 - <<'PY' || true
import os
from pathlib import Path
from huggingface_hub import HfApi
p = Path("finalize_2345.log")
if p.exists():
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(path_or_fileobj=str(p), path_in_repo="reports/finalize_2345.log",
                    repo_id="ntquang0410/qwen4b-tiki-campaign-1792",
                    repo_type="model", commit_message="finalize log")
PY

while [ "$(date +%s)" -lt "$shut_epoch" ]; do sleep 60; done
say "=== 23:45 shutdown ==="
for pat in 'keep-alive[.]sh' 'watchdog_qwen[.]sh' 'wait_and_score_qwen_ab[.]sh' 'queue_qwen_jobs[.]sh'; do
  pkill -f "$pat" 2>/dev/null || true
done
E="shutdown_2345.log"
{
  echo "[$(date -u +%FT%TZ)] shutdown 23:45; finalize log above."
} > "$E"
python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(path_or_fileobj="shutdown_2345.log", path_in_repo="reports/shutdown_2345.log",
                repo_id="ntquang0410/qwen4b-tiki-campaign-1792",
                repo_type="model", commit_message="shutdown 2345")
PY
sync
/sbin/shutdown -h now
