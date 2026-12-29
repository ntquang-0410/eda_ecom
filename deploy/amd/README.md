# AMD MI300X demo server — Qwen3-4B + LoRA zh→vi

- GPU: AMD Instinct MI300X VF (gfx942, 196,288 MB VRAM)
- Runtime: Docker container `rocm` (ROCm 10.2.0, PyTorch 2.15.0+rocm10.2.0, transformers 5.27.1, peft 0.22.0)
- Base model: `/shared-docker/models/Qwen3-4B`
- Adapter: `/shared-docker/adapters/adapter_natural_seed42` (HF: `ntquang0410/qwen4b-zh-vi-campaign/qwen4b_zhvi_s42/adapter_final`)
- Server: `/shared-docker/zhvi_server.py` (FastAPI + uvicorn, port 8000 inside container; host publishes 0.0.0.0:8000)
- API key file: `/shared-docker/api_key.txt` (do not commit)
- Public endpoint: `http://165.245.128.151:8000/v1`
- Model name: `zh-vi`

## Start / stop

```bash
bash deploy/amd/serve.sh
# stop
docker exec rocm pkill -f '[z]hvi_server.py' || true
```

## Features

- `/v1/models`, `/v1/chat/completions` (OpenAI compatible)
- Bearer API key auth
- Tag protection: `<t0>...</t0>`, `<v0/>` via sentinels, restored after translation
- Batch chunking: 3 items/request
- Greedy decoding, `enable_thinking=False`

## Test

```bash
KEY=$(cat /shared-docker/api_key.txt)
curl http://165.245.128.151:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KEY" \
  -d '{"model":"zh-vi","messages":[{"role":"system","content":"Giữ nguyên tên thương hiệu và mã SKU"},{"role":"user","content":"产品名称：不锈钢保温杯，容量500ml，颜色：黑色"}],"max_tokens":256,"temperature":0}'
```
