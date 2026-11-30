#!/usr/bin/env bash
# Chờ wait_and_score.sh xong (train + chấm COMET), rồi:
#   1) đo loss train/dev từ checkpoint (GPU đã trống)
#   2) tổng hợp 5 seed + bootstrap + biểu đồ + cập nhật CANONICAL_EVAL_V2.md
#   3) push HF
# Chạy ngầm: nohup bash finalize_nllb_campaign.sh >/dev/null 2>&1 &
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1

export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
export HF_REPO_ID="${HF_REPO_ID:-ntquang0410/nllb-tiki-campaign-1792}"
LOG="finalize_nllb.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }

say "=== finalize start; chờ wait_and_score.sh ==="
while pgrep -f 'wait_and_score[.]sh' >/dev/null 2>&1; do
  say "wait_and_score still running"
  sleep 300
done
say "wait_and_score đã kết thúc; chờ 60s"
sleep 60

n=$(ls .artifacts/canonical/nllb_a_1792/seed*.parquet \
       .artifacts/canonical/nllb_b_sub427_1792/seed*.parquet 2>/dev/null | wc -l)
say "canonical artefacts: $n/10"

if [ "$n" -ge 1 ]; then
  say "chạy check_loss_curve (train + dev)"
  python3 tools/check_loss_curve.py --steps 100,200,300,400,final || say "check_loss_curve FAIL"
else
  say "không có artefact — bỏ qua loss curve"
fi

say "tổng hợp 5 seed + push HF"
python3 tools/synthesize_nllb_5seed.py --push || say "synthesis FAIL"

say "=== finalize done ==="
