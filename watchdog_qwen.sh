#!/usr/bin/env bash
# Watchdog cho campaign Qwen4B: stall/VRAM/job chết; cảnh báo qua OpenCode.
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1
LOG="watchdog_qwen.log"
STATE="watchdog_qwen_state"
LOCK=".watchdog_qwen.lock"
INTERVAL="${INTERVAL:-600}"
SEND="${SEND:-1}"
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[$(date -u +%FT%TZ)] watchdog_qwen đã chạy" >>"$LOG"
  exit 0
fi
say() { echo "[$(date -u +%FT%TZ)] $*" >>"$LOG"; }
say "watchdog_qwen start (pid=$$, interval=${INTERVAL}s, send=$SEND)"
while true; do
  ts=$(date -u +%FT%TZ)
  trainers=$(pgrep -f 'train_weight_quota_gpu[.]py' | grep -v 'bash -c' | wc -l)
  vram=$(amd-smi metric --gpu 0 2>/dev/null | awk '/USED_VRAM/{print $2; exit}')
  alerts=()

  if grep -alE 'Traceback|HIP error|CUDA out of memory|Killed' log_qwen4b_*.txt >/dev/null 2>&1; then
    alerts+=("log error Qwen (Traceback/OOM/HIP)")
  fi
  if [ -n "${vram:-}" ] && [ "$vram" -gt 192000 ]; then
    alerts+=("VRAM cao: ${vram} MB")
  fi

  # Run còn sống nhưng log quá cũ (>60 phút).
  for run in runs/qwen4b_*; do
    [ -d "$run" ] || continue
    name=$(basename "$run")
    pid=$(pgrep -f -- "--out $run" | head -1)
    [ -z "$pid" ] && continue
    log="log_${name}.txt"
    if [ -f "$log" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      cpu=$(ps -o pcpu= -p "$pid" 2>/dev/null | tr -d ' ')
      cpu_int=${cpu%%.*}
      # Chỉ coi là chết nếu log cũ >2h VÀ CPU gần 0; CPU cao = đang chạy chậm.
      if [ "$age" -gt 7200 ] && [ "${cpu_int:-0}" -lt 5 ]; then
        alerts+=("$name stalled: log ${age}s cpu=${cpu:-?}%")
      fi
    fi
  done

  if ! pgrep -f 'wait_and_score_qwen[.]sh' >/dev/null 2>&1 \
     && ! pgrep -f 'train_weight_quota_gpu[.]py' >/dev/null 2>&1 \
     && ! pgrep -f 'queue_qwen_jobs[.]sh' >/dev/null 2>&1 \
     && [ ! -f reports/QWEN_CAMPAIGN_SCORES.md ]; then
    alerts+=("không còn daemon điều phối Qwen")
  fi
  if ! pgrep -f 'keep-alive[.]sh' >/dev/null 2>&1; then
    alerts+=("keep-alive.sh không chạy")
  fi

  say "trainers=$trainers vram=${vram:-?} alerts=${#alerts[@]}"
  if [ ${#alerts[@]} -gt 0 ]; then
    msg="⚠️ Qwen watchdog $ts | trainers=$trainers vram=${vram:-?} | $(printf '%s; ' "${alerts[@]}")"
    echo "$msg" >>"$LOG"
    now=$(date +%s); last=$(cat "$STATE" 2>/dev/null || echo 0)
    if [ $((now-last)) -ge 1800 ]; then
      echo "$now" >"$STATE"
      if [ "$SEND" = "1" ] && [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
        timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" >/dev/null 2>&1 &
        say "đã gửi cảnh báo"
      fi
    fi
  fi
  sleep "$INTERVAL" 9>&-
done
