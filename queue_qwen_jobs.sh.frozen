#!/usr/bin/env bash
# Xếp hàng job ablation H2/H3: chỉ chạy khi còn <=9 trainer và VRAM < 178 GB.
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1
LOG="queue_qwen.log"
while true; do
  n=$(pgrep -af 'train_weight_quota_gpu[.]py' | grep -v 'bash -c' | wc -l)
  vram=$(amd-smi metric --gpu 0 2>/dev/null | awk '/USED_VRAM/{print $2; exit}')
  echo "[$(date -u +%FT%TZ)] queue: trainers=$n vram=${vram:-?}" >>"$LOG"
  if [ "$n" -le 9 ] && [ -n "${vram:-}" ] && [ "$vram" -lt 178000 ]; then
    rm -rf runs/qwen4b_h2h3_ablation_s42
    echo "[$(date -u +%FT%TZ)] launching H2H3 ablation" >>"$LOG"
    nohup python3 tools/train_weight_quota_gpu.py \
      --model /mnt/scratch/models/Qwen3-4B --dataset H --data-root data/qwen_root \
      --configs natural --seed 42 --tokens 4000000 --steps 500 \
      --max-seq 1792 --eval-max-seq 1792 --micro-batch 1 --save-every 100 \
      --upload-script upload_qwen_ckpt.sh --out runs/qwen4b_h2h3_ablation_s42 \
      > log_qwen4b_h2h3_ablation_s42.txt 2>&1 &
    break
  fi
  sleep 300
done
