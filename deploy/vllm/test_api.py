#!/usr/bin/env python3
"""Smoke test for the public vLLM endpoint (single item + tag batch)."""
import json
from pathlib import Path

from openai import OpenAI

ROOT = Path("/content/vllm")
url = (ROOT / "tunnel_url.txt").read_text().strip()
client = OpenAI(base_url=url + "/v1", api_key="dummy", timeout=180)

SYSTEM = ("You are a professional Simplified Chinese-to-Vietnamese e-commerce translator. "
          "Translate the user text into Vietnamese. Preserve numbers, units and brand names. "
          "Return only the translation, no explanation.")

single = "产品名称：不锈钢保温杯，容量500ml，颜色：黑色"
r = client.chat.completions.create(
    model="zh-vi",
    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": single}],
    max_tokens=256, temperature=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print("SINGLE:", r.choices[0].message.content)

batch = [
    "仅剩<t0>2件</t0> 库存 <v0/>",
    "价格：<t1>¥99.00</t1> <v1/>",
    "颜色：<t2>黑色</t2> <v2/>",
]
r2 = client.chat.completions.create(
    model="zh-vi",
    messages=[{"role": "system", "content": "Giữ nguyên tên thương hiệu và mã SKU"},
              {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}],
    max_tokens=512, temperature=0,
)
print("BATCH:", r2.choices[0].message.content)
print("URL:", url)
