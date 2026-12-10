---
title: Qwen3-4B 1688 Translator
emoji: 🈶
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: apache-2.0
---

# Qwen3-4B — Dịch Việt → Trung cho 1688

Adapter: **Qwen3-4B A-natural seed 42** (legacy), base `Qwen/Qwen3-4B`.

## Chỉ số 1688 (canonical 231 dòng)

| Title | Attribute | Description | Overall |
|---:|---:|---:|---:|
| 0.8291 | 0.8828 | 0.8649 | **0.8584** |

> Đây là weight legacy `max_seq=960`; phù hợp title/attribute/description ngắn–trung bình.

## Cách bật Space

Space dùng **ZeroGPU** (miễn phí, có quota). Cần thêm secret:

1. **Settings → Variables and secrets**: thêm `HF_TOKEN` = read token đọc repo `ntquang0410/qwen4b-tiki-campaign-1792`.
2. Space tự tải base + adapter khi khởi động; lần gọi đầu có thể chậm.
3. Nếu hết quota ZeroGPU, thử lại sau hoặc chuyển sang GPU trả phí T4/A10G.

## Ghi chú

- Adapter nằm tại `legacy/qwen4b_a_natural_s42` trong repo trên.
- License model: **Apache-2.0**.
- Nếu cần description dài chất lượng cao hơn, thay adapter bằng `legacy/qwen4b_b_balanced_s123` (desc 0.9030).
- Đây là demo; production nên dùng backend vLLM/TGI + 4-bit và cache.

## OpenAI-compatible API

- Base URL: `https://ntquang0410-qwen4b-1688-translator.hf.space/v1`
- API key: secret `API_KEY` (đặt trong Settings → Variables and secrets)
- Model: `qwen4b-1688-translator`
- Biến thể đặt `max_tokens`: `qwen4b-1688-title` (64), `qwen4b-1688-attribute` (256), `qwen4b-1688-description` (768)

```python
from openai import OpenAI
client = OpenAI(
    base_url="https://ntquang0410-qwen4b-1688-translator.hf.space/v1",
    api_key="<API_KEY>",
)
r = client.chat.completions.create(
    model="qwen4b-1688-title",
    messages=[{"role": "user", "content": "Áo thun nam cotton form rộng"}],
    max_tokens=64,
)
print(r.choices[0].message.content)
```

```bash
curl -s https://ntquang0410-qwen4b-1688-translator.hf.space/v1/chat/completions   -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json"   -d '{"model":"qwen4b-1688-title","messages":[{"role":"user","content":"Áo thun nam cotton"}],"max_tokens":64}'
```

- `stream=true` chưa hỗ trợ; dùng `stream=false`.
- `temperature` bị bỏ qua (greedy) để giữ chất lượng.
- Đây là API dịch vi→zh, không phải chat general; system prompt được cố định.

