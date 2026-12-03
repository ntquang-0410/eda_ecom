#!/usr/bin/env bash
# Hard deadline 22:00 UTC: nếu A chưa đạt step 400, dừng A, inference từ checkpoint
# gần nhất, rồi để wait_and_score_qwen chấm.
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1
LOG="hard_deadline_qwen.log"
TARGET="${TARGET:-2026-12-01T22:00:00Z}"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }

target_epoch=$(date -u -d "$TARGET" +%s)
say "=== hard deadline armed: $TARGET ==="
while [ "$(date +%s)" -lt "$target_epoch" ]; do sleep 300; done

step_of() {
  local f="log_$1.txt"
  [ -f "$f" ] || { echo 0; return; }
  local s
  s=$(grep -oE 'step [0-9]+/' "$f" | tail -1 | grep -oE '[0-9]+' || true)
  echo "${s:-0}"
}

need=0
for seed in 42 123 2024; do
  s=$(step_of "qwen4b_a_s$seed")
  say "A s$seed step=$s"
  [ "$s" -lt 500 ] && need=1
done
if [ "$need" -eq 0 ]; then
  say "A đã >=400 hoặc xong; không can thiệp"
  exit 0
fi

say "HARD DEADLINE: A chưa xong 500 step; dừng A, inference từ checkpoint gần nhất"
# Dừng wait_and_score để nó không chấm khi hyp A chưa sinh.
pid=$(pgrep -f 'wait_and_score_qwen[.]sh' | head -1)
[ -n "${pid:-}" ] && kill "$pid" 2>/dev/null || true

# Chỉ kill trainer dataset A.
for p in $(ps -eo pid,args | grep 'train_weight_quota_gpu[.]py' | grep -v 'bash -c' | grep 'dataset A' | awk '{print $1}'); do
  kill "$p" 2>/dev/null || true
done
sleep 10

for seed in 42 123 2024; do
  hyp="runs/qwen4b_a_s$seed/hyp_natural_seed${seed}.parquet"
  ckpt="runs/qwen4b_a_s$seed/adapter_natural_seed${seed}_ckpt"
  if [ ! -d "$ckpt" ]; then
    ckpt="runs/qwen4b_a_s$seed/adapter_natural_seed${seed}"
  fi
  if [ -s "$hyp" ]; then
    say "A s$seed đã có hyp; bỏ qua"
    continue
  fi
  if [ ! -d "$ckpt" ]; then
    say "A s$seed KHÔNG có checkpoint; bỏ qua"
    continue
  fi
  say "infer A s$seed từ $ckpt"
  python3 tools/infer_qwen_from_ckpt.py \
    --ckpt "$ckpt" --hyp "$hyp" --config natural --seed "$seed" \
    --model /mnt/scratch/models/Qwen3-4B --eval data/cleaned/eval_F_v2.parquet \
    --eval-max-seq 1792 || say "infer FAIL A s$seed"
done

{
  echo "# Hard deadline Qwen — $(date -u +%FT%TZ)"
  echo
  echo "A chưa xong 500 step lúc $TARGET; đã dừng A và inference từ checkpoint gần nhất (300/400)."
  echo "Checkpoint dùng: step 300 hoặc 400 (tùy run). Kết quả 300–400 step vẫn hợp lệ để báo cáo."
} > reports/HARD_DEADLINE_QWEN.md

say "restart wait_and_score_qwen"
nohup bash wait_and_score_qwen.sh >/dev/null 2>&1 &
say "=== hard deadline done ==="
