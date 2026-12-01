#!/usr/bin/env bash
# watchdog_nllb.sh — cảnh báo sớm stall/VRAM/job chết cho campaign NLLB.
# Chỉ đọc log + amd-smi (không chạy inference/train). Khi bất thường, gửi
# cảnh báo vào session OpenCode hiện tại qua `opencode run`.
# Chạy: nohup bash watchdog_nllb.sh >/dev/null 2>&1 &
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1

LOG="watchdog.log"
STATE="watchdog_state"
LOCK=".watchdog.lock"
INTERVAL="${INTERVAL:-600}"
SEND="${SEND:-1}"
ONCE="${ONCE:-0}"
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[$(date -u +%FT%TZ)] watchdog đã chạy, bỏ qua instance mới" >>"$LOG"
  exit 0
fi

say() { echo "[$(date -u +%FT%TZ)] $*" >>"$LOG"; }
say "watchdog start (pid=$$, interval=${INTERVAL}s, send=$SEND)"

while true; do
  ts=$(date -u +%FT%TZ)
  trainers=$(pgrep -fc 'train_nllb[.]py' 2>/dev/null || true)
  trainers=${trainers:-0}
  vram=$(amd-smi metric --gpu 0 2>/dev/null | awk '/USED_VRAM/{print $2; exit}')
  alerts=()

  # Campaign đã xong hoàn toàn -> dừng watchdog.
  if [ "$trainers" -eq 0 ] && [ -f reports/NLLB_5SEED_RESULTS.md ] \
     && ! pgrep -f 'wait_and_score[.]sh' >/dev/null 2>&1 \
     && ! pgrep -f 'finalize_nllb_campaign[.]sh' >/dev/null 2>&1; then
    say "campaign hoàn tất; watchdog dừng"
    break
  fi

  # Lỗi trong log.
  if grep -alE 'Traceback|HIP error|CUDA out of memory|Killed' log_nllb_*.txt >/dev/null 2>&1; then
    alerts+=("log error (Traceback/OOM/HIP)")
  fi

  # VRAM sát trần.
  if [ -n "${vram:-}" ] && [ "$vram" -gt 194000 ]; then
    alerts+=("VRAM cao: ${vram} MB")
  fi

  # Từng run: job chết không có adapter_final/hyp, hoặc log quá cũ khi còn train.
  for run in runs/nllb_*_s*; do
    [ -d "$run" ] || continue
    name=$(basename "$run")
    if [ -f "$run/adapter_final/adapter_model.safetensors" ]; then
      continue  # đã train xong, có thể đang eval
    fi
    if [ -f "$run/hyp_seed"*.parquet ]; then
      continue
    fi
    if ! pgrep -f -- "--out $run" >/dev/null 2>&1; then
      alerts+=("$name chết: không còn process, thiếu adapter_final/hyp")
      continue
    fi
    log="log_${name}.txt"
    if [ -f "$log" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      if [ "$age" -gt 2700 ]; then
        alerts+=("$name stalled: log không cập nhật ${age}s")
      fi
    fi
  done

  # Handoff giữa các stage là bình thường: chỉ báo nếu không còn daemon nào
  # và chưa có báo cáo cuối.
  if ! pgrep -f 'wait_and_score[.]sh' >/dev/null 2>&1 \
     && ! pgrep -f 'finalize_nllb_campaign[.]sh' >/dev/null 2>&1 \
     && ! pgrep -f 'final_report_and_cleanup[.]sh' >/dev/null 2>&1 \
     && [ ! -f reports/FINAL_SCIENTIFIC_REPORT.md ]; then
    alerts+=("không còn daemon điều phối (wait/finalize/final_report)")
  fi
  if ! pgrep -f 'keep-alive[.]sh' >/dev/null 2>&1; then
    alerts+=("keep-alive.sh không chạy")
  fi

  say "trainers=$trainers vram=${vram:-?} alerts=${#alerts[@]}"
  if [ ${#alerts[@]} -gt 0 ]; then
    msg="⚠️ NLLB watchdog $ts | trainers=$trainers vram=${vram:-?} | $(printf '%s; ' "${alerts[@]}")"
    echo "$msg" >>"$LOG"
    now=$(date +%s); last=$(cat "$STATE" 2>/dev/null || echo 0)
    if [ $((now - last)) -ge 1800 ]; then
      echo "$now" >"$STATE"
      if [ "$SEND" = "1" ] && [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
        timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" \
          >/dev/null 2>&1 &
        say "đã gửi cảnh báo qua opencode session"
      else
        say "SEND=0 hoặc thiếu opencode/session; chỉ ghi log"
      fi
    fi
  fi

  [ "$ONCE" = "1" ] && break
  sleep "$INTERVAL" 9>&-
done
