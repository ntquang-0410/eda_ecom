#!/usr/bin/env bash
# Hard shutdown 08:00 UTC 2026-12-02, sau best-effort final push + verify.
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1
export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
LOG="shutdown_0800.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }
TARGET="2026-12-02T08:00:00Z"
target_epoch=$(date -u -d "$TARGET" +%s)
say "=== shutdown armed: $TARGET ==="
while [ "$(date +%s)" -lt "$target_epoch" ]; do sleep 300; done

say "=== 08:00 UTC: final push + verify ==="
python3 tools/master_report.py --push || say "MASTER_REPORT push FAIL"
python3 tools/verify_hf_qwen.py --json || say "VERIFY QWEN FAIL"
python3 tools/verify_hf_backup.py --final || say "VERIFY NLLB FAIL"

# Push log best-effort.
python3 - <<'PY' || true
import os
from pathlib import Path
from huggingface_hub import HfApi
p = Path("shutdown_0800.log")
if p.exists():
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(path_or_fileobj=str(p), path_in_repo="reports/shutdown_0800.log",
                    repo_id="ntquang0410/qwen4b-tiki-campaign-1792",
                    repo_type="model", commit_message="shutdown log")
PY

say "stopping daemons"
for pat in 'keep-alive[.]sh' 'watchdog_qwen[.]sh' 'wait_and_score_qwen[.]sh' 'queue_qwen_jobs[.]sh'; do
  pkill -f "$pat" 2>/dev/null || true
done
sync
say "SHUTDOWN NOW"
/sbin/shutdown -h now
