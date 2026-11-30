#!/usr/bin/env bash
# Chờ wait_and_score.sh xong (train + chấm COMET), rồi:
#   1) sửa các hyp rỗng để coverage = 100% + re-score các run đã sửa
#   2) đo loss train/dev từ checkpoint (GPU đã trống)
#   3) tổng hợp 5 seed + bootstrap + biểu đồ + cập nhật CANONICAL_EVAL_V2.md
#   4) push HF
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

# 1) Sửa hyp rỗng (nếu có) + re-score.
rm -f reports/fixed_runs.txt
say "kiểm tra hyp rỗng"
python3 tools/fix_empty_hyp.py --out-list reports/fixed_runs.txt || say "fix_empty_hyp FAIL"

if [ -s reports/fixed_runs.txt ]; then
  while IFS=, read -r run cell seed nfix; do
    [ -z "${run:-}" ] && continue
    say "re-score $cell seed $seed (đã sửa $nfix hyp rỗng)"
    python3 tools/score_canonical.py \
      --cell "$cell" --seed "$seed" --hyp "runs/$run/hyp_seed$seed.parquet" \
      --compute-comet \
      --adapter-path "runs/$run/adapter_final" \
      --base-model facebook/nllb-200-distilled-600M \
      --model "nllb-200-distilled-600M+lora" \
      --token-budget 4000000 \
      --note "re-score after fixing empty hyp (coverage 100%)" \
      || say "re-score FAIL $cell seed $seed"
  done < reports/fixed_runs.txt
else
  say "không có hyp rỗng cần sửa"
fi

# 2) Learning curve train/dev từ checkpoint.
if [ "$n" -ge 1 ]; then
  say "chạy check_loss_curve (train + dev)"
  python3 tools/check_loss_curve.py --steps 100,200,300,400,final || say "check_loss_curve FAIL"
else
  say "không có artefact — bỏ qua loss curve"
fi

# 3) Tổng hợp + push.
say "tổng hợp 5 seed + push HF"
python3 tools/synthesize_nllb_5seed.py --push || say "synthesis FAIL"

say "=== finalize done ==="
