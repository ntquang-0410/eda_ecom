# vLLM Endpoint — Qwen3-4B + LoRA zh→vi

## Kiến trúc

```text
Internet
  │
  ▼
Cloudflare Quick Tunnel  (https://*.trycloudflare.com)
  │
  ▼
localhost:8000  — JSON/tag proxy  (proxy.py)
  │  - bảo vệ <t0>...</t0>, <v0/>, ...
  │  - chunk batch lớn (3 câu/request)
  │  - ép JSON array đúng số phần tử
  ▼
localhost:8001  — vLLM OpenAI server
  │  - base: Qwen/Qwen3-4B
  │  - LoRA: zh-vi (adapter_natural_seed42)
  ▼
Colab L4 23GB
```

## Trạng thái hiện tại (snapshot)

| Mục | Giá trị |
|---|---|
| Public URL | `https://maternity-mime-participate-pearl.trycloudflare.com` |
| Endpoint | `/v1/chat/completions` |
| Model | `zh-vi` |
| Proxy | port **8000** |
| vLLM | port **8001** |
| vLLM PID | 14913 |
| Proxy PID | 16842 |
| cloudflared PID | 16870 |
| GPU | ~18.6 GB / 23 GB |

> URL Quick Tunnel chỉ sống theo session Colab. Nếu session bị thu hồi, chạy lại
> `setup.sh` hoặc `start_vllm.sh` + `start_tunnel.sh` để lấy URL mới.

## Cài đặt từ đầu

```bash
cd /content/vllm
bash setup.sh
```

`setup.sh` sẽ:
1. Cài `vllm`, `cloudflared`, `openai`, `huggingface_hub`, `fastapi`, `uvicorn`, `httpx`.
2. Tải binary `cloudflared`.
3. Tải `Qwen/Qwen3-4B` + adapter `qwen4b_zhvi_s42/adapter_final`.
4. Chạy vLLM ở port **8001**.
5. Chạy proxy ở port **8000**.
6. Mở Cloudflare Tunnel, lưu URL vào `tunnel_url.txt`.

## Chạy thủ công

```bash
# vLLM
pkill -f '[v]llm.entrypoints.openai.api_server' || true
setsid nohup bash /content/vllm/start_vllm.sh > /content/vllm/vllm_server.log 2>&1 &

# proxy
pkill -f '[u]vicorn proxy:app' || true
python3 /content/vllm/launch_proxy.py

# tunnel
bash /content/vllm/start_tunnel.sh

# test
python3 /content/vllm/test_api.py
```

## Dừng

```bash
bash /content/vllm/stop_all.sh
```

## Gọi API

### curl

```bash
URL=$(cat /content/vllm/tunnel_url.txt)
curl "$URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "zh-vi",
    "messages": [
      {"role": "system", "content": "Giữ nguyên tên thương hiệu và mã SKU"},
      {"role": "user", "content": "产品名称：不锈钢保温杯，容量500ml，颜色：黑色"}
    ],
    "max_tokens": 256,
    "temperature": 0
  }'
```

### Python

```python
from openai import OpenAI

client = OpenAI(base_url="https://maternity-mime-participate-pearl.trycloudflare.com/v1",
                api_key="dummy")
resp = client.chat.completions.create(
    model="zh-vi",
    messages=[
        {"role": "system", "content": "Giữ nguyên tên thương hiệu và mã SKU"},
        {"role": "user", "content": "产品名称：不锈钢保温杯，容量500ml，颜色：黑色"},
    ],
    max_tokens=256,
    temperature=0,
)
print(resp.choices[0].message.content)
```

## Xử lý thẻ placeholder

Proxy thay thẻ bằng sentinel trước khi gửi model:

```text
<t0>2件</t0>  →  ⟦T0⟧2件⟦/T0⟧
<v0/>         →  ⟦V0⟧
```

Sau khi dịch, proxy restore lại đúng thẻ gốc. Nếu thiếu thẻ, log ghi
`WARN missing tags [...]` trong `proxy.log`.

## Chunking

- Batch > 8 câu được chia **3 câu/request**.
- Nếu một chunk trả JSON lỗi/cụt → retry từng câu riêng lẻ.
- `repetition_penalty=1.05` để giảm lặp.

## Log

```text
/content/vllm/vllm_server.log     # vLLM
/content/vllm/proxy_server.log    # uvicorn proxy
/content/vllm/proxy.log           # request/response + tag warnings
/content/vllm/cloudflared.log     # tunnel
/content/vllm/tunnel_url.txt      # URL public
```

## Kết quả eval zh→vi

| Tập | COMET-da | Empty |
|---|---:|---:|
| Gốc (reference người) | **0.8238** | 0 |
| Siêu Eval (Qwen3.8-27B) | **0.8120** | 0 |

## Lưu ý

- Đây là **Quick Tunnel**, không có uptime guarantee.
- Không commit token/secret vào repo.
- Nếu cần URL cố định, dùng Cloudflare Named Tunnel + domain riêng.
- Adapter gốc trên HF: `ntquang0410/qwen4b-zh-vi-campaign/qwen4b_zhvi_s42/adapter_final`.
