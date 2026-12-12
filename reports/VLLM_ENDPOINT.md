# vLLM Endpoint — Qwen3-4B + LoRA zh→vi

**Trạng thái:** đang chạy trên Colab A100 40GB
**Cập nhật:** 2026-12-12 ~16:07 UTC

## Public endpoint

```text
https://sensitivity-result-uniprotkb-mind.trycloudflare.com
```

> Đây là Cloudflare Quick Tunnel, không có uptime guarantee. URL sẽ hết hiệu lực khi
> session A100 bị thu hồi hoặc tunnel bị dừng.

## Model

| Tên | Loại | Đường dẫn |
|---|---|---|
| `zh-vi` | LoRA adapter (Qwen3-4B) | `/content/vllm/adapters/adapter_natural_seed42` |
| `/content/vllm/models/Qwen3-4B` | Base model | `/content/vllm/models/Qwen3-4B` |

## Ví dụ gọi API

### curl

```bash
curl https://sensitivity-result-uniprotkb-mind.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "zh-vi",
    "messages": [
      {"role": "system", "content": "You are a professional Simplified Chinese-to-Vietnamese e-commerce translator. Translate the user text into Vietnamese. Preserve numbers, units and brand names. Return only the translation, no explanation."},
      {"role": "user", "content": "产品名称：不锈钢保温杯，容量500ml，颜色：黑色"}
    ],
    "max_tokens": 256,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://sensitivity-result-uniprotkb-mind.trycloudflare.com/v1",
    api_key="dummy",
)
resp = client.chat.completions.create(
    model="zh-vi",
    messages=[
        {"role": "system", "content": "You are a professional Simplified Chinese-to-Vietnamese e-commerce translator. Translate the user text into Vietnamese. Preserve numbers, units and brand names. Return only the translation, no explanation."},
        {"role": "user", "content": "产品名称：不锈钢保温杯，容量500ml，颜色：黑色"},
    ],
    max_tokens=256,
    temperature=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

## Kết quả test

| Input | Output |
|---|---|
| 产品名称：不锈钢保温杯，容量500ml，颜色：黑色 | Tên sản phẩm: Ly giữ nhiệt inox, dung tích 500ml, màu đen |
| 外贸新款大容量可扩容商务电脑包多隔层多功能手提休闲双肩包批发 | Túi đựng máy tính công sở có thể mở rộng dung tích lớn mới xuất khẩu, túi xách đa năng nhiều ngăn, bán buôn |

## File trên A100

```text
/content/vllm/vllm_server.log       # log vLLM
/content/vllm/cloudflared.log       # log tunnel
/content/vllm/tunnel_url.txt        # URL public
/content/vllm/api_test_results.json # kết quả test
/content/vllm/ENDPOINT.md           # file này
```

## Lưu ý vận hành

- Server dùng `--gpu-memory-utilization 0.85`, `--max-model-len 2048`, `--max-lora-rank 16`.
- GPU hiện dùng ~34 GB / 40 GB.
- Nếu session A100 bị thu hồi, cần chạy lại vLLM + cloudflared và lấy URL mới.
