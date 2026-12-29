# AMD MI300X — vLLM ROCm + LoRA zh→vi

## Architecture

```text
Internet → http://165.245.128.151:8000/v1
  → proxy.py (port 8000): tag protection, chunk 3, JSON array, auth passthrough
  → vLLM ROCm OpenAI server (port 8001): Qwen3-4B + LoRA zh-vi
```

## Runtime
- Image: `rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`
- vLLM: `0.32.1.dev0+g5df63a720.d20261119.rocm102`
- Torch: `2.14.0+rocm10.2.0`
- GPU: AMD Instinct MI300X VF (gfx942, 196,288 MB)
- Container: `vllm` (name), port `8000:8000`
- Base model: `/shared-docker/models/Qwen3-4B`
- Adapter: `/shared-docker/adapters/adapter_natural_seed42`
- API key file: `/shared-docker/api_key.txt`
- API key: xem `/shared-docker/api_key.txt` (không commit key vào repo)
- Model name: `zh-vi`

## vLLM args
- `--enable-lora --lora-modules zh-vi=/shared-docker/adapters/adapter_natural_seed42`
- `--max-lora-rank 16 --max-model-len 2048 --gpu-memory-utilization 0.85`
- `--default-chat-template-kwargs '{"enable_thinking": false}'`
- `--api-key <key> --host 0.0.0.0 --port 8001 --enforce-eager`

## Start / restart

```bash
bash deploy/amd_vllm/run_container.sh
# or
docker restart vllm
```

Logs:
```text
/shared-docker/vllm_rocm.log
/shared-docker/proxy_server.log
/shared-docker/proxy.log
```

## Test

```bash
KEY=$(cat /shared-docker/api_key.txt)
curl http://165.245.128.151:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KEY" \
  -d '{"model":"zh-vi","messages":[{"role":"system","content":"Giữ nguyên tên thương hiệu và mã SKU"},{"role":"user","content":"产品名称：不锈钢保温杯，容量500ml，颜色：黑色"}],"max_tokens":256,"temperature":0}'
```

## Verified
- `/v1` POST (app alias) → HTTP 200
- `/v1/chat/completions` → 200
- Missing API key → 401
- Tag batch 6 items: `<t0>...</t0>`, `<v0/>` preserved
- 13-title batch: 13/13 unique
- VRAM ~166.6 GB / 196.3 GB (vLLM 0.85)

## Tối ưu batch (2026-12-29)

- Chunk 3 item/request, chạy song song tối đa 8 request (`asyncio.gather` + `Semaphore(8)`).
- Dùng `structured_outputs: {"json": {"type":"array","items":{"type":"string"},"minItems":k,"maxItems":k}}` (vLLM 0.32 dùng `structured_outputs`, không dùng `guided_json`).
- `repetition_penalty=1.10` để tránh loop lặp từ.
- `max_tokens` thích ứng theo tổng độ dài source: `min(1536, max(256, 3*total_chars+128))`.
- Cache dịch trong bộ nhớ (LRU 20k, key = hash(system prompt) + source item); chỉ cache khi đủ tag và khác source.
- Restore tag mạnh cho biến thể `⟧/T0⟧`, `⟹T0⟹`, `[T0]`...; retry item lẻ nếu thiếu tag.
- Kết quả đo: batch 30 item ~7.7s (cold), batch 23 item ~7.1s (cold), warm cache ~0.016s.

## Xử lý lỗi extension (LOI_EXTENSION.md)

- `TAG_MISMATCH`: robust restore sentinel (`⟧/T0⟧`, `⟹T0⟹`, `⟨T0⟩`, ...) + `repair_tags` chèn thẻ thiếu theo vị trí tương đối; retry item nếu vẫn thiếu.
- `UNTRANSLATED_ECHO`: phát hiện tỷ lệ Hán ≥60% hoặc output == source; retry adapter ở `temperature=0.2`; nếu vẫn echo → fallback base `/shared-docker/models/Qwen3-4B`.
- `INVALID_RESPONSE`: `structured_outputs` JSON array đúng k phần tử.
- `TIMEOUT`: batch 30 item ~7,7s cold; warm cache ~0,015s.
- `/v1` alias tránh HTTP 404 khi extension POST vào `/v1`.
