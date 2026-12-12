#!/usr/bin/env bash
# Auto-resume A100 training qua giới hạn phiên 1h của Colab.
#
# Nguyên tắc an toàn:
# - KHÔNG bao giờ kill trainer đang chạy.
# - Chỉ recreate session sau >=3 lần SSH thất bại liên tiếp (>=3 phút).
# - Resume từ checkpoint mới nhất trên HF (step kế tiếp).
# - Dừng khi có adapter final hoặc đã đạt step >= 1500.
set -uo pipefail
cd /content/eda_ecom || exit 1

LOG="auto_resume_a100.log"
CTRL="/tmp/cm-colab-a100"
BUNDLE="/content/eda_ecom/.bundle/zhvi_bundle2.tgz"
HF_REPO="ntquang0410/qwen4b-zh-vi-campaign"
RUN="qwen4b_zhvi_s42"
TARGET_STEPS=1500
COLAB="${COLAB_BIN:-/root/.local/bin/colab}"
KEYRING_DIR="$HOME/.local/share/python_keyring"
PERSIST_KEYRING="/content/eda_ecom/.secrets/keyring_pass.cfg"

# Khôi phục token Colab đã persist (nếu /root bị reset)
mkdir -p "$KEYRING_DIR" /content/eda_ecom/.secrets
chmod 700 /content/eda_ecom/.secrets 2>/dev/null || true
if [ ! -s "$KEYRING_DIR/keyring_pass.cfg" ] && [ -s "$PERSIST_KEYRING" ]; then
  cp "$PERSIST_KEYRING" "$KEYRING_DIR/keyring_pass.cfg"
  chmod 600 "$KEYRING_DIR/keyring_pass.cfg"
  echo "[$(date -u +%FT%TZ)] restored keyring from $PERSIST_KEYRING" >>"$LOG"
fi

PERSIST_BUNDLE="/content/eda_ecom/.colab-bundle"
# Khôi phục bundle SSH nếu /root bị reset
if [ ! -x "$HOME/.local/bin/colab-ssh" ] && [ -x "$PERSIST_BUNDLE/colab-ssh" ]; then
  mkdir -p "$HOME/.local/bin"
  cp "$PERSIST_BUNDLE/colab-ssh" "$HOME/.local/bin/colab-ssh"
  cp "$PERSIST_BUNDLE/colab-relogin" "$HOME/.local/bin/colab-relogin" 2>/dev/null || true
  chmod +x "$HOME/.local/bin/colab-ssh" "$HOME/.local/bin/colab-relogin" 2>/dev/null || true
fi
if [ ! -s "$HOME/.ssh/config" ] && [ -s "$PERSIST_BUNDLE/config" ]; then
  mkdir -p "$HOME/.ssh"
  cp "$PERSIST_BUNDLE/config" "$HOME/.ssh/config"
  chmod 600 "$HOME/.ssh/config"
fi
if [ ! -x "$HOME/.local/bin/colab" ] && [ -s "$PERSIST_BUNDLE/colab-wrapper" ]; then
  cp "$PERSIST_BUNDLE/colab-wrapper" "$HOME/.local/bin/colab"
  chmod +x "$HOME/.local/bin/colab"
fi
[ -x "$COLAB" ] || COLAB="$(command -v colab || true)"

SSH_BASE=(ssh -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes
          -o ConnectTimeout=20 -o ControlPath="$CTRL" -o ProxyCommand=none)

say() { echo "[$(date -u +%FT%TZ)] $*" >>"$LOG"; }
rsh() { "${SSH_BASE[@]}" colab_a100 "$@"; }

hf_token() {
  sed -n 's/^HF_TOKEN[[:space:]]*=[[:space:]]*//p' .env 2>/dev/null | tr -d '\r' | xargs
}

latest_step() {
  HF_TOKEN="$(hf_token)" python3 - <<'PY' 2>/dev/null
import os,re
from huggingface_hub import HfApi
fs=HfApi(token=os.environ.get("HF_TOKEN")).list_repo_files("ntquang0410/qwen4b-zh-vi-campaign",repo_type="model")
steps=[int(m.group(1)) for f in fs for m in [re.match(r"qwen4b_zhvi_s42/step(\d+)/",f)] if m]
print(max(steps) if steps else 0)
PY
}

start_master() {
  ssh -O exit -o ControlPath="$CTRL" colab_a100 >/dev/null 2>&1 || true
  rm -f "$CTRL"
  sleep 3
  nohup ssh -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes \
    -o ControlMaster=yes -o ControlPath="$CTRL" -o ControlPersist=yes \
    -o ServerAliveInterval=30 -N colab_a100 >/tmp/colab_a100_master.log 2>&1 &
  sleep 5
}

wait_ssh() {
  for _ in $(seq 1 40); do
    if rsh 'true' >/dev/null 2>&1; then return 0; fi
    sleep 10
  done
  return 1
}

push_bundle() {
  rsh 'mkdir -p /content/zhvi' || return 1
  rsh 'tar xzf - -C /content/zhvi' < "$BUNDLE" || return 1
  printf 'HF_TOKEN=%s\n' "$(hf_token)" | rsh 'cat > /content/zhvi/.env && chmod 600 /content/zhvi/.env' || return 1
}

ensure_model() {
  rsh 'test -f /content/zhvi/Qwen3-4B/config.json' && return 0
  say "download Qwen3-4B"
  rsh 'cd /content/zhvi && python3 -u - <<"PY"
import re
from pathlib import Path
from huggingface_hub import snapshot_download
m=re.search(r"^HF_TOKEN\s*=\s*(.+)$",Path("/content/zhvi/.env").read_text(),re.M)
snapshot_download("Qwen/Qwen3-4B",local_dir="/content/zhvi/Qwen3-4B",token=(m.group(1).strip() if m else ""),
  allow_patterns=["*.json","*.safetensors","*.model","tokenizer*","*.txt"])
print("MODEL_OK")
PY'
}

launch_train() {
  local start="$1" adapter="$2"
  local init=""
  [ -n "$adapter" ] && init="--init-adapter $adapter"
  say "launch train start_step=$start adapter=${adapter:-fresh}"
  rsh "cd /content/zhvi && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup python3 tools/train_weight_quota_gpu.py \
    --model /content/zhvi/Qwen3-4B --dataset M --data-root data/zhvi_root --configs natural \
    --seed 42 --tokens 12000000 --steps $TARGET_STEPS --max-seq 1536 --eval-max-seq 1536 \
    --micro-batch 4 --save-every 50 --upload-script upload_qwen_zhvi_ckpt.sh \
    $init --start-step $start --out runs/$RUN > train.log 2>&1 < /dev/null & echo LAUNCHED=\$!"
}

download_ckpt() {
  local step="$1"
  local path="/content/zhvi/hf/$RUN/step$step"
  say "download HF checkpoint step$step"
  rsh "HF_TOKEN=\$(sed -n 's/^HF_TOKEN[[:space:]]*=[[:space:]]*//p' /content/zhvi/.env | tr -d '\r' | xargs) \
    python3 -c \"import os;from huggingface_hub import snapshot_download;snapshot_download('$HF_REPO',repo_type='model',local_dir='/content/zhvi/hf',allow_patterns=['$RUN/step$step/*'],token=os.environ['HF_TOKEN'])\"" || { say "download step$step FAILED"; return 1; }
  if rsh "test -s '$path/adapter_model.safetensors'"; then
    echo "$path"; return 0
  fi
  say "checkpoint step$step thiếu adapter_model.safetensors -> không resume"
  return 1
}

recover_session() {
  # Ưu tiên kiểm tra trainer qua colab exec (không cần SSH) trước khi stop.
  local st="unknown"
  printf 'import subprocess\nprint(subprocess.run("pgrep -f '[t]rain_weight_quota_gpu.py' >/dev/null && echo RUNNING || echo STOPPED",shell=True,capture_output=True,text=True).stdout.strip())\n' > /tmp/check_train_status.py
  st=$(timeout 120 "$COLAB" exec -s colab_a100 -f /tmp/check_train_status.py --timeout 90 2>/dev/null | tail -1)
  say "recover: colab exec trainer=$st"
  if [ "$st" = "RUNNING" ]; then
    # Runtime còn sống, chỉ SSH/proxy hỏng -> KHÔNG stop. Dọn proxy cũ rồi nối lại.
    say "runtime còn sống, chỉ nối lại SSH (không stop)"
    pkill -f 'colab ssh --proxy-mode -s colab_a100' >/dev/null 2>&1 || true
    rm -f "$CTRL"
    sleep 3
    start_master
    if wait_ssh; then say "SSH nối lại OK"; return 0; fi
    say "vẫn không nối lại được; giữ nguyên runtime, thử sau"; return 1
  fi

  say "RECOVERY: recreate A100 session (trainer=$st)"
  ssh -O exit -o ControlPath="$CTRL" colab_a100 >/dev/null 2>&1 || true
  rm -f "$CTRL"
  local bal
  bal=$(timeout 40 "$COLAB" usage 2>/dev/null | sed -n 's/.*Current balance:[[:space:]]*\([0-9.]*\).*/\1/p' | head -1)
  say "Colab balance=${bal:-unknown} CU"
  if [ -n "${bal:-}" ] && awk "BEGIN{exit !($bal < 20)}"; then
    say "QUOTA_ALERT: balance thấp (${bal} CU) — tạm dừng tạo session 30 phút"
    sleep 1800
    return 1
  fi
  timeout 120 "$COLAB" stop -s colab_a100 >/dev/null 2>&1 || true
  sleep 5
  timeout 420 "$COLAB" new -s colab_a100 --gpu A100 > /tmp/colab_new.out 2>&1
  local newrc=$?
  cat /tmp/colab_new.out >>"$LOG"
  if [ "$newrc" -ne 0 ]; then
    if grep -qiE 'quota|session limit|compute unit|balance|assignment|limit reached|resource|exhaust' /tmp/colab_new.out; then
      say "QUOTA_ALERT: colab new bị giới hạn/quota — xem /tmp/colab_new.out; nghỉ 30 phút"
      sleep 1800
    fi
    say "colab new FAILED (rc=$newrc)"; return 1
  fi
  start_master
  wait_ssh || { say "SSH không lên sau recreate"; return 1; }
  push_bundle || { say "push bundle failed"; return 1; }
  ensure_model || { say "model download failed"; return 1; }
  local n; n=$(latest_step)
  say "latest HF step=$n"
  if [ "${n:-0}" -ge "$TARGET_STEPS" ]; then
    say "đã đủ $TARGET_STEPS step, không train lại"; return 0
  fi
  local adapter=""
  if [ "${n:-0}" -gt 0 ]; then
    adapter=$(download_ckpt "$n") || { say "ckpt download failed"; return 1; }
    launch_train "$n" "$adapter"
  else
    launch_train 0 ""
  fi
  return 0
}

say "auto-resume start pid=$$"

eval_done() { rsh 'test -f /content/zhvi/runs/zhvi_eval/score_report.json' >/dev/null 2>&1; }
eval_running() { rsh "pgrep -f '[e]val_zh_vi_campaign.sh' >/dev/null 2>&1" >/dev/null 2>&1; }
pull_eval() {
  mkdir -p reports/zhvi_eval
  scp -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes \
      -o ControlPath="$CTRL" -o ProxyCommand=none -r \
      colab_a100:/content/zhvi/runs/zhvi_eval/. reports/zhvi_eval/ 2>/dev/null || true
}
run_eval() {
  say "launch eval zh->vi (A100)"
  rsh 'cd /content/zhvi && nohup bash eval_zh_vi_campaign.sh > eval_launch.log 2>&1 & echo EVAL=$!'
}

fails=0
while true; do
  # persist token Colab (token có thể được refresh)
  if [ -s "$KEYRING_DIR/keyring_pass.cfg" ]; then
    cp -f "$KEYRING_DIR/keyring_pass.cfg" "$PERSIST_KEYRING" 2>/dev/null || true
    chmod 600 "$PERSIST_KEYRING" 2>/dev/null || true
  fi
  if ! ssh -O check -o ControlPath="$CTRL" colab_a100 >/dev/null 2>&1; then
    start_master
  fi
  out=$(rsh 'mkdir -p /content/zhvi && cd /content/zhvi || exit 3; pgrep -f "[t]rain_weight_quota_gpu.py" >/dev/null && echo RUNNING || echo STOPPED; grep -aE "step [0-9]+/" train.log 2>/dev/null | tail -1; test -d runs/qwen4b_zhvi_s42/adapter_natural_seed42 && echo DONE || true; nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1' 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    fails=$((fails + 1))
    say "SSH fail #$fails"
    if [ "$fails" -ge 3 ]; then
      if recover_session; then
        fails=0; sleep 30
      else
        say "recover failed -> nghỉ 10 phút"; fails=0; sleep 600
      fi
      continue
    fi
    sleep 60
    continue
  fi
  fails=0
  if echo "$out" | grep -q DONE; then
    if eval_done; then pull_eval; say "eval xong -> stop auto-resume"; break; fi
    if eval_running; then say "train DONE, eval đang chạy"; sleep 120; continue; fi
    run_eval; sleep 120; continue
  fi
  if echo "$out" | grep -q RUNNING; then
    step=$(echo "$out" | sed -n '2p')
    if [ "$step" != "${last_step_log:-}" ]; then
      say "RUNNING $step"
      last_step_log="$step"
    fi
    sleep 120
    continue
  fi
  # SSH OK nhưng trainer không chạy
  n=$(latest_step)
  say "trainer STOPPED; latest HF step=$n"
  if [ "${n:-0}" -ge "$TARGET_STEPS" ]; then
    if eval_done; then pull_eval; say "đạt $TARGET_STEPS step + eval xong -> stop"; break; fi
    if eval_running; then say "đạt $TARGET_STEPS step, eval đang chạy"; sleep 120; continue; fi
    run_eval; sleep 120; continue
  fi
  # bootstrap runtime mới/trống
  if ! rsh 'test -d /content/zhvi/data/zhvi_root' >/dev/null 2>&1; then
    say "bootstrap: push bundle"; if ! push_bundle; then say "bootstrap: push_bundle FAILED"; sleep 60; continue; fi
  fi
  if ! rsh 'test -f /content/zhvi/Qwen3-4B/config.json' >/dev/null 2>&1; then
    say "bootstrap: ensure model"; if ! ensure_model; then say "bootstrap: ensure_model FAILED"; sleep 60; continue; fi
  fi
  adapter=""
  if [ "${n:-0}" -gt 0 ]; then
    adapter=$(download_ckpt "$n") || { say "ckpt download failed"; sleep 60; continue; }
  fi
  launch_train "${n:-0}" "$adapter"
  sleep 60
done
say "auto-resume end"
