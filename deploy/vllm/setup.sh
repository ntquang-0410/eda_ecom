#!/usr/bin/env bash
# One-shot setup: vLLM + LoRA + JSON/tag proxy + Cloudflare Quick Tunnel.
set -euo pipefail
ROOT="${ROOT:-/content/vllm}"
mkdir -p "$ROOT/models" "$ROOT/adapters"
cd "$ROOT"

echo "[1/6] install packages"
python3 -m pip install -q vllm cloudflared openai huggingface_hub fastapi uvicorn httpx

echo "[2/6] cloudflared binary"
if ! command -v cloudflared >/dev/null 2>&1; then
  wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -O /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi
cloudflared --version

echo "[3/6] download base model + LoRA adapter"
HF_TOKEN="${HF_TOKEN:-}" python3 - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path("/content/vllm")
tok = os.environ.get("HF_TOKEN", "")
env = root / ".env"
if not tok and env.exists():
    for line in env.read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            tok = line.split("=", 1)[1].strip()
snapshot_download("Qwen/Qwen3-4B", local_dir=str(root / "models/Qwen3-4B"),
                  token=tok, allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "*.txt"])
ad = snapshot_download("ntquang0410/qwen4b-zh-vi-campaign", repo_type="model",
                       local_dir=str(root / "adapters_hf"), token=tok,
                       allow_patterns=["qwen4b_zhvi_s42/adapter_final/*"])
src = Path(ad) / "qwen4b_zhvi_s42/adapter_final"
dst = root / "adapters/adapter_natural_seed42"
dst.mkdir(parents=True, exist_ok=True)
for fn in ["adapter_config.json", "adapter_model.safetensors"]:
    shutil.copy2(src / fn, dst / fn)
print("MODELS_OK")
PY

echo "[4/6] start vLLM on 8001"
pkill -f '[v]llm.entrypoints.openai.api_server' 2>/dev/null || true
sleep 3
setsid nohup bash "$ROOT/start_vllm.sh" > "$ROOT/vllm_server.log" 2>&1 < /dev/null &
for i in $(seq 1 120); do
  if curl -s -m 3 http://localhost:8001/v1/models | grep -q '"zh-vi"'; then
    echo "VLLM_READY"; break
  fi
  sleep 5
done

echo "[5/6] start JSON/tag proxy on 8000"
pkill -f '[u]vicorn proxy:app' 2>/dev/null || true
sleep 2
python3 "$ROOT/launch_proxy.py"
for i in $(seq 1 30); do
  if curl -s -m 3 http://localhost:8000/v1/models | grep -q '"zh-vi"'; then
    echo "PROXY_READY"; break
  fi
  sleep 2
done

echo "[6/6] start Cloudflare tunnel"
bash "$ROOT/start_tunnel.sh"

echo "DONE"
echo "URL: $(cat "$ROOT/tunnel_url.txt")"
