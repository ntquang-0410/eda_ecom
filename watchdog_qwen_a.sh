#!/usr/bin/env bash
# Watchdog A: chỉ kill nếu log cũ >60 phút VÀ CPU <5% (stall thật), rồi infer từ ckpt.
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1
LOG="watchdog_qwen_a.log"
STATE="watchdog_qwen_a_state"
LOCK=".watchdog_qwen_a.lock"
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
exec 9>"$LOCK"
flock -n 9 || exit 0
say() { echo "[$(date -u +%FT%TZ)] $*" >>"$LOG"; }
say "watchdog A start pid=$$"
while true; do
  vram=$(amd-smi metric --gpu 0 2>/dev/null | awk '/USED_VRAM/{print $2; exit}')
  alerts=()
  if [ -n "${vram:-}" ] && [ "$vram" -gt 192000 ]; then alerts+=("VRAM cao $vram MB"); fi
  for seed in 42 123 2024; do
    run="runs/qwen4b_a_s$seed"
    [ -d "$run" ] || continue
    pid=$(pgrep -f -- "--out $run" | head -1)
    [ -z "$pid" ] && continue
    log="log_qwen4b_a_s$seed.txt"
    [ -f "$log" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$log") ))
    cpu=$(ps -o pcpu= -p "$pid" 2>/dev/null | tr -d ' ')
    cpu_int=${cpu%%.*}
    if [ "$age" -gt 3600 ] && [ "${cpu_int:-0}" -lt 5 ]; then
      say "A s$seed STALL log=${age}s cpu=${cpu:-?}% -> kill + infer"
      kill "$pid" 2>/dev/null || true
      sleep 5
      ckpt="runs/qwen4b_a_s$seed/adapter_natural_seed${seed}_ckpt"
      hyp="runs/qwen4b_a_s$seed/hyp_natural_seed${seed}.parquet"
      [ -d "$ckpt" ] || ckpt="runs/qwen4b_a_s$seed/adapter_natural_seed${seed}"
      if [ -d "$ckpt" ]; then
        python3 tools/infer_qwen_from_ckpt.py --ckpt "$ckpt" --hyp "$hyp" \
          --config natural --seed "$seed" --model /mnt/scratch/models/Qwen3-4B \
          --eval data/cleaned/eval_F_v2.parquet --eval-max-seq 1792 || true
      fi
      alerts+=("A s$seed stalled; đã kill + infer từ $ckpt")
    fi
  done
  if [ ${#alerts[@]} -gt 0 ]; then
    msg="⚠️ Qwen A watchdog $(date -u +%FT%TZ): $(printf '%s; ' "${alerts[@]}")"
    echo "$msg" >>"$LOG"
    now=$(date +%s); last=$(cat "$STATE" 2>/dev/null || echo 0)
    if [ $((now-last)) -ge 1800 ] && [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
      echo "$now" >"$STATE"
      timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" >/dev/null 2>&1 &
    fi
  fi
  sleep 600 9>&-
done
