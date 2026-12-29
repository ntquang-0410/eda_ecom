import json
import os
import re
import time
import uuid
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("BASE_MODEL", "/shared-docker/models/Qwen3-4B")
ADAPTER = os.environ.get("ADAPTER", "/shared-docker/adapters/adapter_natural_seed42")
API_KEY = os.environ.get("API_KEY") or Path("/shared-docker/api_key.txt").read_text().strip()
LOG = Path("/shared-docker/zhvi_server.log")

TAG_PAIR = re.compile(r"<(t\d+)>(.*?)</\1>", re.S)
TAG_SELF = re.compile(r"<(v\d+)\s*/>")
TAG_INSTR = (" Preserve every token of the form ⟦...⟧ exactly. "
             "Do not translate, remove, rename, or alter these tokens.")
JSON_INSTR = (" Return ONLY a valid JSON array of Vietnamese translations, same order, "
              "exactly the same number of strings. No markdown, no code fences, no explanation.")
SYSTEM_DEFAULT = ("You are a professional Simplified Chinese-to-Vietnamese e-commerce translator. "
                  "Translate the user text into Vietnamese. Preserve numbers, units and brand names. "
                  "Return only the translation, no explanation.")


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


# ---------------- tag protection ----------------
def protect_tags(text: str):
    mapping = {}

    def pair(m):
        name, inner = m.group(1), m.group(2)
        op, cl = f"⟦{name.upper()}⟧", f"⟦/{name.upper()}⟧"
        mapping[op] = f"<{name}>"
        mapping[cl] = f"</{name}>"
        return op + inner + cl

    def self_closing(m):
        name = m.group(1)
        key = f"⟦{name.upper()}⟧"
        mapping[key] = f"<{name}/>"
        return key

    text = TAG_PAIR.sub(pair, text)
    text = TAG_SELF.sub(self_closing, text)
    return text, mapping


def restore_tags(text: str, mapping: dict) -> str:
    def repl(m):
        slash = "/" if m.group(1) else ""
        name = m.group(2).upper()
        return mapping.get(f"⟦{slash}{name}⟧", m.group(0))

    text = re.sub(r"[⟦⟧\[【\]]*(/?)([TtVv]\d+)[⟧\]】]", repl, text)
    for key, tag in mapping.items():
        text = text.replace(key, tag)
    return text


def extract_items(text: str):
    text = str(text or "")
    candidates = [text]
    m = re.search(r"(\[.*\])", text, re.S)
    if m:
        candidates.append(m.group(1))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list) and obj and all(isinstance(x, str) for x in obj):
                return len(obj), [str(x) for x in obj]
            if isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                        return len(v), [str(x) for x in v]
        except Exception:
            pass
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    items = []
    for line in lines:
        m = re.match(r"^\s*\d+\s*[\.\)]\s*(.*)$", line)
        if m:
            items.append(m.group(1).strip())
    if len(items) > 1:
        return len(items), items
    if len(lines) > 1:
        return len(lines), lines
    return 1, [text.strip()]


def parse_items(content: str, n: int):
    try:
        obj = json.loads(content)
        if isinstance(obj, list) and len(obj) == n:
            return [str(x) for x in obj]
    except Exception:
        pass
    s = content.strip()
    if s and not s.startswith("["):
        s = "[" + s
    if s and not s.endswith("]"):
        s = s + "]"
    try:
        obj = json.loads(s)
        if isinstance(obj, list) and len(obj) == n:
            return [str(x) for x in obj]
    except Exception:
        pass
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    items = []
    for line in lines:
        m = re.match(r"^\s*\d+\s*[\.\)]\s*(.*)$", line)
        if m:
            items.append(m.group(1).strip())
    if len(items) == n:
        return items
    if len(lines) == n:
        return lines
    return None


# ---------------- model ----------------
log("loading tokenizer/model")
tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"

base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
adapter_loaded = os.path.isfile(os.path.join(ADAPTER, "adapter_model.safetensors"))
if adapter_loaded:
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, ADAPTER)
    MODEL_NAME = "zh-vi"
else:
    model = base
    MODEL_NAME = "qwen3-4b-base"
model.eval()
log(f"loaded model={MODEL_NAME} adapter_loaded={adapter_loaded}")

_lock = torch.inference_mode()


def generate(messages, max_new_tokens=1024):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    enc = tok(prompt, return_tensors="pt").to("cuda")
    with _lock:
        out = model.generate(**enc, max_new_tokens=int(max_new_tokens), do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    text = re.sub(r"</?think\b[^>]*>?", "", text, flags=re.I)
    return text.strip()


app = FastAPI()


@app.middleware("http")
async def auth_mw(request: Request, call_next):
    if request.url.path.startswith("/v1/"):
        if request.headers.get("authorization", "") != f"Bearer {API_KEY}":
            return JSONResponse({"error": "invalid api key"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "adapter_loaded": adapter_loaded}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model",
                                        "owned_by": "local", "root": BASE_MODEL}]}


@app.post("/v1")
@app.post("/v1/")
async def chat_v1_alias(request: Request):
    return await chat(request)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    model_req = body.get("model") or MODEL_NAME
    if model_req == "zh-vi" and not adapter_loaded:
        return JSONResponse({"error": "adapter zh-vi chưa được nạp; model hiện tại là qwen3-4b-base"},
                            status_code=404)
    if model_req not in (MODEL_NAME, "zh-vi", "qwen3-4b-base"):
        return JSONResponse({"error": f"unknown model {model_req}"}, status_code=404)

    msgs = body.get("messages", [])
    user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    n, items = extract_items(user)
    log(f"REQ model={model_req} n={n} user={user[:300]!r}")
    protected, maps = [], []
    for item in items:
        p, m = protect_tags(item)
        protected.append(p)
        maps.append(m)

    max_tokens = min(1024, int(body.get("max_tokens", 1024) or 1024))
    if n > 1:
        out = []
        for start in range(0, n, 3):
            chunk = protected[start:start + 3]
            cmaps = maps[start:start + 3]
            cmsgs = [dict(m) for m in msgs]
            for m in cmsgs:
                if m.get("role") == "system":
                    m["content"] = str(m.get("content", "")) + TAG_INSTR + JSON_INSTR
            for m in reversed(cmsgs):
                if m.get("role") == "user":
                    m["content"] = json.dumps(chunk, ensure_ascii=False)
                    break
            if not cmsgs or cmsgs[0].get("role") != "system":
                cmsgs.insert(0, {"role": "system", "content": (TAG_INSTR + JSON_INSTR).strip()})
            content = generate(cmsgs, max_tokens)
            log(f"CHUNK k={len(chunk)} raw={content[:300]!r}")
            parsed = parse_items(content, len(chunk))
            if not parsed:
                if len(chunk) > 1:
                    parsed = []
                    for t in chunk:
                        one = generate([{"role": "system", "content": (TAG_INSTR + JSON_INSTR).strip()},
                                        {"role": "user", "content": t}], max_tokens)
                        p = parse_items(one, 1)
                        parsed.append(p[0] if p else t)
                else:
                    parsed = chunk
            for item, mp in zip(parsed, cmaps):
                out.append(restore_tags(item, mp))
        content = json.dumps(out, ensure_ascii=False)
    else:
        cmsgs = [dict(m) for m in msgs]
        for m in cmsgs:
            if m.get("role") == "system":
                m["content"] = str(m.get("content", "")) + TAG_INSTR
        for m in reversed(cmsgs):
            if m.get("role") == "user":
                m["content"] = protected[0]
                break
        if not cmsgs or cmsgs[0].get("role") != "system":
            cmsgs.insert(0, {"role": "system", "content": TAG_INSTR.strip()})
        content = restore_tags(generate(cmsgs, max_tokens), maps[0])

    log(f"RESP n={n} content={content[:300]!r}")
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
