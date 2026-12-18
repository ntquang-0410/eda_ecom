import copy
import json
import re
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

UP = "http://127.0.0.1:8001"
LOG = Path("/content/vllm/proxy.log")
app = FastAPI()

TAG_PAIR = re.compile(r"<(t\d+)>(.*?)</\1>", re.S)
TAG_SELF = re.compile(r"<(v\d+)\s*/>")
TAG_INSTR = (" Preserve every token of the form ⟦...⟧ exactly. "
             "Do not translate, remove, rename, or alter these tokens.")


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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
    for key, tag in mapping.items():
        text = text.replace(key, tag)
    return text


def missing_tags(text: str, mapping: dict):
    return [k for k in mapping if k not in text]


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


async def call_chunk(client, headers, req, texts, maps, depth=0):
    msgs = copy.deepcopy(req.get("messages", []))
    k = len(texts)
    for m in msgs:
        if m.get("role") == "system":
            c = str(m.get("content", ""))
            c = re.sub(r"array of \d+ strings", f"array of {k} strings", c)
            c = re.sub(r"exactly \d+ strings", f"exactly {k} strings", c)
            m["content"] = c + TAG_INSTR + (
                " Return ONLY a valid JSON array of Vietnamese translations, "
                "same order, exactly the same number of strings. "
                "No markdown, no code fences, no explanation.")
    for m in reversed(msgs):
        if m.get("role") == "user":
            m["content"] = json.dumps(texts, ensure_ascii=False)
            break
    if not msgs or msgs[0].get("role") != "system":
        msgs.insert(0, {"role": "system", "content": TAG_INSTR.strip()})
    payload = {
        "model": req.get("model", "zh-vi"),
        "messages": msgs,
        "max_tokens": min(1024, int(req.get("max_tokens", 1024) or 1024)),
        "temperature": 0,
        "repetition_penalty": 1.05,
    }
    r = await client.post(f"{UP}/v1/chat/completions",
                          content=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={**headers, "content-type": "application/json"})
    resp = r.json()
    content = resp["choices"][0]["message"]["content"]
    log(f"CHUNK k={k} raw={content[:500]!r}")
    parsed = parse_items(content, k)
    if not parsed:
        log(f"CHUNK k={k} PARSE_FAIL depth={depth}")
        if k > 1 and depth < 1:
            out = []
            for t, mp in zip(texts, maps):
                out.extend(await call_chunk(client, headers, req, [t], [mp], depth + 1))
            return out
        parsed = texts  # fallback: keep protected source (tags intact)
    out = []
    for item, mp in zip(parsed, maps):
        miss = missing_tags(item, mp)
        if miss:
            log(f"WARN missing tags {miss} in {item[:100]!r}")
        out.append(restore_tags(item, mp))
    return out


@app.api_route("/{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length")}
    clean_path = path.replace("//", "/").strip("/")
    if request.method == "POST" and clean_path in ("v1", "chat/completions", "v1/chat/completions"):
        path = "v1/chat/completions"
    url = f"{UP}/{path}"
    async with httpx.AsyncClient(timeout=300) as client:
        if request.method == "POST" and path == "v1/chat/completions":
            try:
                req = json.loads(body)
            except Exception:
                req = None
            if req is not None and not req.get("stream"):
                msgs = req.get("messages", [])
                user = next((m.get("content", "") for m in reversed(msgs)
                             if m.get("role") == "user"), "")
                n, items = extract_items(user)
                log(f"BODY {json.dumps(req, ensure_ascii=False)[:2000]}")
                log(f"REQ n={n} user={user[:800]!r}")

                protected, maps = [], []
                for item in items:
                    p, m = protect_tags(item)
                    protected.append(p)
                    maps.append(m)

                if n > 8:
                    chunk = 3
                    out = []
                    for start in range(0, n, chunk):
                        out.extend(await call_chunk(
                            client, headers, req,
                            protected[start:start + chunk],
                            maps[start:start + chunk]))
                    content = json.dumps(out, ensure_ascii=False)
                    resp = {
                        "id": "chatcmpl-proxy",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req.get("model", "zh-vi"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    }
                    return JSONResponse(resp)

                # single chunk
                if msgs and msgs[0].get("role") == "system":
                    msgs[0]["content"] = str(msgs[0].get("content", "")) + TAG_INSTR
                else:
                    msgs.insert(0, {"role": "system", "content": TAG_INSTR.strip()})
                if n > 1:
                    for m in reversed(msgs):
                        if m.get("role") == "user":
                            m["content"] = json.dumps(protected, ensure_ascii=False)
                            break
                    if msgs[0].get("role") == "system":
                        msgs[0]["content"] += (" Return ONLY a valid JSON array of Vietnamese translations, "
                                               "same order, exactly the same number of strings. "
                                               "No markdown, no explanation.")
                else:
                    for m in reversed(msgs):
                        if m.get("role") == "user":
                            m["content"] = protected[0]
                            break
                req["messages"] = msgs
                body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                headers["content-type"] = "application/json"

                r = await client.post(url, content=body, headers=headers)
                try:
                    resp = r.json()
                    content = resp["choices"][0]["message"]["content"]
                    log(f"RESP n={n} raw={content[:1000]!r}")
                    if n > 1:
                        parsed = parse_items(content, n)
                        if parsed:
                            restored = []
                            for item, mp in zip(parsed, maps):
                                miss = missing_tags(item, mp)
                                if miss:
                                    log(f"WARN missing tags {miss} in {item[:100]!r}")
                                restored.append(restore_tags(item, mp))
                            resp["choices"][0]["message"]["content"] = json.dumps(restored, ensure_ascii=False)
                            log(f"RESP wrapped={resp['choices'][0]['message']['content'][:1000]!r}")
                    else:
                        miss = missing_tags(content, maps[0])
                        if miss:
                            log(f"WARN missing tags {miss} in single {content[:100]!r}")
                        resp["choices"][0]["message"]["content"] = restore_tags(content, maps[0])
                    return JSONResponse(resp, status_code=r.status_code)
                except Exception as exc:
                    log(f"RESP parse ERR {exc}")
                    return Response(content=r.content, status_code=r.status_code,
                                    headers=dict(r.headers))
        r = await client.request(request.method, url, content=body, headers=headers)
    return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))
