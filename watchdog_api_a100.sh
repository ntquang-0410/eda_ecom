#!/usr/bin/env bash
# Watchdog A100 + H1 scoring. Chỉ đọc log/SSH, không can thiệp job.
set -u
cd /content/eda_ecom || exit 1
LOG="watchdog_api_a100.log"
STATE="watchdog_api_a100_state"
LOCK=".watchdog_api_a100.lock"
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
CTRL="/tmp/cm-colab-a100"
SSH="ssh -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes -o ControlPath=$CTRL -o ProxyCommand=none"

exec 9>"$LOCK"
flock -n 9 || exit 0
say() { echo "[$(date -u +%FT%TZ)] $*" >>"$LOG"; }
say "watchdog start pid=$$"
while true; do
  alerts=()
  # H1 scoring
  if ! pgrep -f 'api_score_h1\.py' >/dev/null 2>&1; then
    if [ ! -f data/cleaned/H1_scored_5000.parquet ]; then
      alerts+=("H1 scoring không chạy và chưa có file final")
    fi
  fi
  # A100
  out=$($SSH colab_a100 'cd /content/zhvi 2>/dev/null || exit 2; pgrep -f "[t]rain_weight_quota_gpu.py" >/dev/null && echo RUNNING || echo STOPPED; stat -c %Y train.log 2>/dev/null; grep -aE "step [0-9]+/" train.log 2>/dev/null | tail -1' 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    alerts+=("A100 SSH/session không phản hồi")
  else
    status=$(echo "$out" | head -1)
    mtime=$(echo "$out" | sed -n '2p')
    step=$(echo "$out" | sed -n '3p')
    if [ "$status" = "STOPPED" ]; then
      # xong hẳn thì có adapter final; nếu không -> chết
      if ! $SSH colab_a100 'test -d /content/zhvi/runs/qwen4b_zhvi_s42/adapter_natural_seed42' 2>/dev/null; then
        alerts+=("A100 trainer STOPPED, chưa có adapter final")
      fi
    elif [ -n "$mtime" ]; then
      age=$(( $(date +%s) - mtime ))
      [ "$age" -gt 2400 ] && alerts+=("A100 log không cập nhật ${age}s ($step)")
    fi
  fi
  # API backtranslate
  if ! pgrep -f 'api_backtranslate_h1\.py' >/dev/null 2>&1; then
    if [ -f data/cleaned/H1_scored_5000.parquet ] && [ ! -f data/cleaned/H1_vi_zh_augmented.parquet ]; then
      alerts+=("back-translate không chạy dù H1 đã chấm xong")
    fi
  fi
  # Auto-resume A100
  if ! pgrep -f 'auto_resume_a100\.sh' >/dev/null 2>&1 && ! pgrep -f 'auto_resume_a100' >/dev/null 2>&1; then
    alerts+=("auto-resume A100 không chạy")
  fi

  # Quota / session-limit alerts từ auto-resume (chỉ dòng mới)
  if [ -f auto_resume_a100.log ]; then
    cur=$(wc -l < auto_resume_a100.log)
    last=$(cat watchdog_quota_cursor 2>/dev/null || echo 0)
    if [ "$cur" -gt "$last" ]; then
      hit=$(tail -n "+$((last + 1))" auto_resume_a100.log 2>/dev/null \
        | grep -iE 'QUOTA_ALERT|session limit|compute units|balance thấp|limit reached|exhaust' | tail -1)
      [ -n "$hit" ] && alerts+=("QUOTA/SESSION LIMIT: $hit")
      echo "$cur" > watchdog_quota_cursor
    fi
  fi

  # Milestones
  snum=$(echo "${step:-}" | grep -oE 'step [0-9]+' | grep -oE '[0-9]+' | head -1)
  if [ "${snum:-0}" -ge 500 ] && ! grep -q '^step500$' watchdog_milestones 2>/dev/null; then
    alerts+=("MILESTONE: A100 đã đạt step ${snum} (${step})")
    echo step500 >> watchdog_milestones
  fi
  if [ -f data/cleaned/H1_vi_zh_augmented.parquet ] && ! grep -q '^backtrans$' watchdog_milestones 2>/dev/null; then
    alerts+=("MILESTONE: back-translate H1 xong -> H1_vi_zh_augmented.parquet")
    echo backtrans >> watchdog_milestones
  fi

  say "alerts=${#alerts[@]} ${alerts[*]:-}"
  if [ ${#alerts[@]} -gt 0 ]; then
    msg="⚠️ Watchdog A100/API $(date -u +%FT%TZ): $(printf '%s; ' "${alerts[@]}")"
    echo "$msg" >>"$LOG"
    now=$(date +%s); last=$(cat "$STATE" 2>/dev/null || echo 0)
    if [ $((now-last)) -ge 1800 ] && [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
      echo "$now" >"$STATE"
      timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" >/dev/null 2>&1 &
    fi
  fi
  sleep 600 9>&-
done
