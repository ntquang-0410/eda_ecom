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
BUNDLE="/tmp/zhvi_bundle2.tgz"
HF_REPO="ntquang0410/qwen4b-zh-vi-campaign"
RUN="qwen4b_zhvi_s42"
TARGET_STEPS=1500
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
  rsh "cd /content/zhvi && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python3 tools/train_weight_quota_gpu.py \
    --model /content/zhvi/Qwen3-4B --dataset M --data-root data/zhvi_root --configs natural \
    --seed 42 --tokens 12000000 --steps $TARGET_STEPS --max-seq 1536 --eval-max-seq 1536 \
    --micro-batch 4 --save-every 50 --upload-script upload_qwen_zhvi_ckpt.sh \
    $init --start-step $start --out runs/$RUN > train.log 2>&1 & echo LAUNCHED=\$!"
}

download_ckpt() {
  local step="$1"
  say "download HF checkpoint step$step"
  rsh "HF_TOKEN=\$(sed -n 's/^HF_TOKEN[[:space:]]*=[[:space:]]*//p' /content/zhvi/.env | tr -d '\r' | xargs) \
    python3 -c \"import os;from huggingface_hub import snapshot_download;snapshot_download('$HF_REPO',repo_type='model',local_dir='/content/zhvi/hf',allow_patterns=['$RUN/step$step/*'],token=os.environ['HF_TOKEN'])\"" || return 1
  echo "/content/zhvi/hf/$RUN/step$step"
}

recover_session() {
  # Ưu tiên kiểm tra trainer qua colab exec (không cần SSH) trước khi stop.
  local st="unknown"
  printf 'import subprocess\nprint(subprocess.run("pgrep -f train_weight_quota_gpu.py >/dev/null && echo RUNNING || echo STOPPED",shell=True,capture_output=True,text=True).stdout.strip())\n' > /tmp/check_train_status.py
  st=$(timeout 120 colab exec -s colab_a100 -f /tmp/check_train_status.py --timeout 90 2>/dev/null | tail -1)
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
  timeout 120 colab stop -s colab_a100 >/dev/null 2>&1 || true
  sleep 5
  if ! timeout 420 colab new -s colab_a100 --gpu A100 >>"$LOG" 2>&1; then
    say "colab new FAILED"; return 1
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
fails=0
while true; do
  if ! ssh -O check -o ControlPath="$CTRL" colab_a100 >/dev/null 2>&1; then
    start_master
  fi
  out=$(rsh 'cd /content/zhvi 2>/dev/null || exit 3; pgrep -f train_weight_quota_gpu.py >/dev/null && echo RUNNING || echo STOPPED; grep -aE "step [0-9]+/" train.log 2>/dev/null | tail -1; test -d runs/qwen4b_zhvi_s42/adapter_natural_seed42 && echo DONE || true; nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1' 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    fails=$((fails + 1))
    say "SSH fail #$fails"
    if [ "$fails" -ge 3 ]; then
      recover_session || say "recover failed, thử lại sau"
      fails=0
    fi
    sleep 60
    continue
  fi
  fails=0
  echo "$out" | grep -q DONE && { say "adapter final đã có -> stop auto-resume"; break; }
  if echo "$out" | grep -q RUNNING; then
    step=$(echo "$out" | sed -n '2p')
    say "RUNNING $step"
    # nếu checkpoint đã đạt đích nhưng trainer vẫn chạy nốt eval thì cứ để chạy
    sleep 120
    continue
  fi
  # SSH OK nhưng trainer không chạy
  n=$(latest_step)
  say "trainer STOPPED; latest HF step=$n"
  if [ "${n:-0}" -ge "$TARGET_STEPS" ]; then
    say "đạt $TARGET_STEPS step -> stop"; break
  fi
  adapter=""
  if [ "${n:-0}" -gt 0 ]; then
    adapter=$(download_ckpt "$n") || { say "ckpt download failed"; sleep 60; continue; }
  fi
  launch_train "${n:-0}" "$adapter"
  sleep 60
done
say "auto-resume end"
