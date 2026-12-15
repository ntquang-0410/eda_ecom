#!/usr/bin/env bash
cd /content/vllm
exec python3 -m vllm.entrypoints.openai.api_server \
  --model /content/vllm/models/Qwen3-4B \
  --enable-lora \
  --lora-modules zh-vi=/content/vllm/adapters/adapter_natural_seed42 \
  --max-lora-rank 16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-log-requests \
  --port 8001
