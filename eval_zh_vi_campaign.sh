#!/usr/bin/env bash
# Tự động eval zh->vi khi A100 train xong.
#
# Cách dùng trên A100 (sau khi train xong):
#   HF_TOKEN=... bash eval_zh_vi_campaign.sh
#
# Hoặc từ máy local (drives A100 qua SSH ControlMaster):
#   REMOTE=1 bash eval_zh_vi_campaign.sh
#
# Biến môi trường:
#   ADAPTER       đường dẫn adapter (mặc định runs/qwen4b_zhvi_s42/adapter_natural_seed42)
#   HF_CKPT       fallback HF "repo/subfolder" nếu adapter local không có
#   OUT_DIR       thư mục kết quả (mặc định runs/zhvi_eval)
#   WAIT_HOURS    chờ adapter tối đa (mặc định 14)
set -uo pipefail

WORKDIR="${WORKDIR:-/content/zhvi}"
ADAPTER="${ADAPTER:-$WORKDIR/runs/qwen4b_zhvi_s42/adapter_natural_seed42}"
HF_CKPT="${HF_CKPT:-ntquang0410/qwen4b-zh-vi-campaign/qwen4b_zhvi_s42/step1500}"
OUT_DIR="${OUT_DIR:-$WORKDIR/runs/zhvi_eval}"
WAIT_HOURS="${WAIT_HOURS:-14}"
MODEL="${MODEL:-$WORKDIR/Qwen3-4B}"
LOG="${LOG:-$WORKDIR/eval_zhvi.log}"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

if [ "${REMOTE:-0}" = "1" ]; then
  CTRL="${CTRL:-/tmp/cm-colab-a100}"
  HOST="${HOST:-colab_a100}"
  log "remote mode -> $HOST"
  tar czf /tmp/eval_zhvi_bundle.tgz -C "$(dirname "$0")" tools/eval_zh_vi_campaign.py tools/tpu_weight_train.py
  ssh -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes \
      -o ControlPath="$CTRL" -o ProxyCommand=none "$HOST" \
      "mkdir -p $WORKDIR && tar xzf - -C $WORKDIR" < /tmp/eval_zhvi_bundle.tgz || exit 1
  ssh -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes \
      -o ControlPath="$CTRL" -o ProxyCommand=none "$HOST" \
      "WORKDIR=$WORKDIR ADAPTER=$ADAPTER HF_CKPT=$HF_CKPT OUT_DIR=$OUT_DIR WAIT_HOURS=$WAIT_HOURS MODEL=$MODEL LOG=$LOG bash -s" \
      < "$0"
  rc=$?
  log "remote eval rc=$rc; kéo kết quả về"
  mkdir -p reports/zhvi_eval
  scp -F /root/colab-bundle/config -o BatchMode=yes -o ClearAllForwardings=yes \
      -o ControlPath="$CTRL" -o ProxyCommand=none -r "$HOST:$OUT_DIR/." reports/zhvi_eval/ 2>/dev/null || true
  exit $rc
fi

cd "$WORKDIR" || exit 1
# chờ adapter final hoặc trainer kết thúc
waited=0
while [ ! -d "$ADAPTER" ]; do
  if ! pgrep -f 'train_weight_quota_gpu\.py' >/dev/null 2>&1; then
    log "trainer đã dừng và chưa có $ADAPTER -> thử HF fallback $HF_CKPT"
    break
  fi
  if [ "$waited" -ge $((WAIT_HOURS * 60)) ]; then
    log "timeout chờ adapter sau ${WAIT_HOURS}h"; exit 1
  fi
  [ $((waited % 10)) -eq 0 ] && log "chờ adapter... (${waited}m)"
  sleep 60; waited=$((waited + 1))
done

CKPT="$ADAPTER"
[ -d "$CKPT" ] || CKPT="$HF_CKPT"
log "eval adapter=$CKPT -> $OUT_DIR"
export HF_TOKEN="${HF_TOKEN:-$(sed -n 's/^HF_TOKEN[[:space:]]*=[[:space:]]*//p' .env 2>/dev/null | tr -d '\r' | xargs)}"
export PYTHONPATH="$WORKDIR/tools:${PYTHONPATH:-}"

PY=python3
if ! $PY -c 'import comet' >/dev/null 2>&1; then
  VENV="${VENV:-$WORKDIR/venv_comet}"
  if [ ! -x "$VENV/bin/python" ]; then
    log "tạo venv COMET tại $VENV"
    python3 -m venv "$VENV" && "$VENV/bin/pip" -q install --upgrade pip
  fi
  log "cài comet + deps (có thể mất 5-10 phút)"
  "$VENV/bin/pip" -q install "comet==2.2.7" sacrebleu pandas pyarrow openai peft transformers accelerate \
    2>&1 | tail -5
  PY="$VENV/bin/python"
fi

$PY "$WORKDIR/tools/eval_zh_vi_campaign.py" \
  --ckpt "$CKPT" --model "$MODEL" --out-dir "$OUT_DIR" \
  --eval-standard "$WORKDIR/data/cleaned/eval_1688_zh_vi.parquet" \
  --eval-super "$WORKDIR/data/cleaned/eval_1688_super_vi.parquet" \
  2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
log "eval done rc=$rc"
exit $rc
