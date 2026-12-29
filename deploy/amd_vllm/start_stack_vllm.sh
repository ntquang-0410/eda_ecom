#!/usr/bin/env bash
set -uo pipefail
cd /shared-docker
export HF_HOME=/shared-docker/hf_cache
KEY="$(cat /shared-docker/api_key.txt)"

vllm serve /shared-docker/models/Qwen3-4B \
  --enable-lora \
  --lora-modules zh-vi=/shared-docker/adapters/adapter_natural_seed42 \
  --max-lora-rank 16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --api-key "$KEY" \
  --host 0.0.0.0 --port 8001 --enforce-eager \
  > /shared-docker/vllm_rocm.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 120); do
  if curl -s -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/v1/models | grep -q '"zh-vi"'; then
    echo "vllm ready" >> /shared-docker/stack_ready.log
    break
  fi
  sleep 5
done

uvicorn proxy:app --host 0.0.0.0 --port 8000 > /shared-docker/proxy_server.log 2>&1 &
PROXY_PID=$!

wait -n "$VLLM_PID" "$PROXY_PID"
