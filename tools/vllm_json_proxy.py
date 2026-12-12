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


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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


def json_items(content: str, n: int):
    try:
        obj = json.loads(content)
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


@app.api_route("/{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length")}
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
                if n > 1:
                    for m in reversed(msgs):
                        if m.get("role") == "user":
                            m["content"] = json.dumps(items, ensure_ascii=False)
                            break
                    instr = ("\nReturn ONLY a valid JSON array of Vietnamese translations, "
                             "same order, exactly the same number of strings. "
                             "No markdown, no explanation.")
                    if msgs and msgs[0].get("role") == "system":
                        msgs[0]["content"] = str(msgs[0].get("content", "")) + instr
                    else:
                        msgs.insert(0, {"role": "system", "content": instr.strip()})
                    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                    headers["content-type"] = "application/json"
                r = await client.post(url, content=body, headers=headers)
                try:
                    resp = r.json()
                    content = resp["choices"][0]["message"]["content"]
                    log(f"RESP n={n} raw={content[:800]!r}")
                    if n > 1:
                        parsed = json_items(content, n)
                        if parsed:
                            resp["choices"][0]["message"]["content"] = json.dumps(parsed, ensure_ascii=False)
                            log(f"RESP wrapped={resp['choices'][0]['message']['content'][:800]!r}")
                    return JSONResponse(resp, status_code=r.status_code)
                except Exception as exc:
                    log(f"RESP parse ERR {exc}")
                    return Response(content=r.content, status_code=r.status_code,
                                    headers=dict(r.headers))
        r = await client.request(request.method, url, content=body, headers=headers)
    return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))
