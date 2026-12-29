import asyncio
import copy
import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

UP = "http://127.0.0.1:8001"
LOG = Path("/shared-docker/proxy.log")
app = FastAPI()
CACHE = OrderedDict()
CACHE_MAX = 20000


def cache_get(key):
    if key in CACHE:
        CACHE.move_to_end(key)
        return CACHE[key]
    return None


def cache_put(key, value):
    CACHE[key] = value
    CACHE.move_to_end(key)
    while len(CACHE) > CACHE_MAX:
        CACHE.popitem(last=False)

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
    def repl(m):
        slash = "/" if m.group(1) else ""
        name = m.group(2).upper()
        return mapping.get(f"⟦{slash}{name}⟧", m.group(0))

    text = re.sub(r"[⟦⟧\[【】⟹⇒→«»]*(/?)([TtVv]\d+)[⟧\]】⟹⇒→«»]", repl, text)
    for key, tag in mapping.items():
        text = text.replace(key, tag)
    return text


def missing_tags(text: str, mapping: dict):
    return [k for k in mapping if k not in text]


SENT_RE = re.compile(r"⟦(/?[TV]\d+)⟧")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def is_echo(src: str, out: str) -> bool:
    src_han = len(HAN_RE.findall(src))
    if src_han == 0:
        return False
    if out.strip() == src.strip():
        return True
    return len(HAN_RE.findall(out)) / max(1, src_han) >= 0.6


def repair_tags(text: str, protected_src: str, mapping: dict) -> str:
    tokens = [(m.start(), mapping.get(m.group(0)))
              for m in SENT_RE.finditer(protected_src)]
    missing = []
    for pos, tag in tokens:
        if tag and tag not in text:
            missing.append((pos / max(1, len(protected_src)), tag))
    if not missing:
        return text
    base = len(text)
    offset = 0
    for ratio, tag in sorted(missing, key=lambda x: x[0]):
        at = int(ratio * base) + offset
        at = max(0, min(len(text), at))
        text = text[:at] + tag + text[at:]
        offset += len(tag)
    return text


BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "/shared-docker/models/Qwen3-4B")


async def translate_single(client, headers, req, text, mp):
    msgs = [
        {"role": "system", "content": (
            "You are a professional Simplified Chinese-to-Vietnamese e-commerce translator. "
            "Translate the user's Chinese text into Vietnamese. Do NOT copy Chinese text. "
            "Preserve numbers, units, brand names and every ⟦...⟧ token exactly. "
            "Return only the translation.")},
        {"role": "user", "content": text},
    ]
    max_new = min(1024, max(256, int(len(text) * 3) + 128))
    candidates = [req.get("model", "zh-vi")]
    if BASE_MODEL_ID and BASE_MODEL_ID not in candidates:
        candidates.append(BASE_MODEL_ID)
    last = ""
    for i, mid in enumerate(candidates):
        payload = {
            "model": mid,
            "messages": msgs,
            "max_tokens": max_new,
            "temperature": 0.2 if i == 0 else 0.0,
            "repetition_penalty": 1.10,
        }
        r = await client.post(f"{UP}/v1/chat/completions",
                              content=json.dumps(payload, ensure_ascii=False).encode(),
                              headers={**headers, "content-type": "application/json"})
        content = r.json()["choices"][0]["message"]["content"]
        out = restore_tags(content, mp)
        out = repair_tags(out, text, mp)
        last = out
        if not is_echo(text, out) and out.strip():
            return out
    return last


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
    total_chars = sum(len(t) for t in texts)
    max_new = min(1536, max(256, int(total_chars * 3) + 128))
    max_new = min(max_new, int(req.get("max_tokens", 1536) or 1536))
    payload = {
        "model": req.get("model", "zh-vi"),
        "messages": msgs,
        "max_tokens": max_new,
        "temperature": 0,
        "repetition_penalty": 1.10,
        "structured_outputs": {
            "json": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": k,
                "maxItems": k,
            }
        },
    }
    r = await client.post(f"{UP}/v1/chat/completions",
                          content=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={**headers, "content-type": "application/json"})
    resp = r.json()
    content = resp["choices"][0]["message"]["content"]
    finish = resp["choices"][0].get("finish_reason")
    log(f"CHUNK k={k} finish={finish} raw={content[:500]!r}")
    parsed = parse_items(content, k)
    if not parsed:
        log(f"CHUNK k={k} PARSE_FAIL depth={depth}")
        if k == 1:
            parsed = [content.strip()]
        elif depth < 1:
            out = []
            for t, mp in zip(texts, maps):
                out.extend(await call_chunk(client, headers, req, [t], [mp], depth + 1))
            return out
        else:
            parsed = texts  # fallback: keep protected source (tags intact)
    out = []
    for item, mp, src in zip(parsed, maps, texts):
        restored = restore_tags(item, mp)
        miss = [tag for tag in mp.values() if tag not in restored]
        if miss:
            repaired = repair_tags(restored, src, mp)
            miss2 = [tag for tag in mp.values() if tag not in repaired]
            if not miss2:
                restored = repaired
                log(f"REPAIR tags {miss} ok in {item[:100]!r}")
            else:
                log(f"WARN missing tags {miss2} in {item[:100]!r}")
                if k > 1 and depth < 1:
                    retry = await call_chunk(client, headers, req, [src], [mp], depth + 1)
                    restored = retry[0]
        if is_echo(src, restored):
            log(f"ECHO retry in {src[:80]!r}")
            alt = await translate_single(client, headers, req, src, mp)
            if not is_echo(src, alt):
                restored = alt
        out.append(restored)
    return out


@app.api_route("/{path:path}", methods=["GET", "POST", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length")}
    if request.method == "POST" and path in ("v1", "v1/", "chat/completions"):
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

                sys_text = next((m.get("content", "") for m in msgs
                                 if m.get("role") == "system"), "")
                sys_key = hashlib.sha1(sys_text.encode("utf-8")).hexdigest()
                keys = [(sys_key, it) for it in items]
                cached = [cache_get(k) for k in keys]

                if n == 1 and cached[0] is not None:
                    log("CACHE n=1 hit")
                    return JSONResponse({
                        "id": "chatcmpl-proxy",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req.get("model", "zh-vi"),
                        "choices": [{"index": 0, "message": {"role": "assistant",
                                                            "content": cached[0]},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    })

                if n == 1:
                    if msgs and msgs[0].get("role") == "system":
                        msgs[0]["content"] = str(msgs[0].get("content", "")) + TAG_INSTR
                    else:
                        msgs.insert(0, {"role": "system", "content": TAG_INSTR.strip()})
                    for m in reversed(msgs):
                        if m.get("role") == "user":
                            m["content"] = protected[0]
                            break
                    req["messages"] = msgs
                    req["temperature"] = 0
                    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                    headers["content-type"] = "application/json"
                    r = await client.post(url, content=body, headers=headers)
                    try:
                        resp = r.json()
                        content = resp["choices"][0]["message"]["content"]
                        restored = restore_tags(content, maps[0])
                        miss = [tag for tag in maps[0].values() if tag not in restored]
                        if miss:
                            restored = repair_tags(restored, protected[0], maps[0])
                            miss = [tag for tag in maps[0].values() if tag not in restored]
                        if miss:
                            log(f"WARN missing tags {miss} in single {content[:100]!r}")
                        if is_echo(protected[0], restored):
                            log(f"ECHO retry single {protected[0][:80]!r}")
                            alt = await translate_single(client, headers, req, protected[0], maps[0])
                            if not is_echo(protected[0], alt):
                                restored = alt
                        if (not miss and not is_echo(protected[0], restored)
                                and restored.strip() != items[0].strip()):
                            cache_put(keys[0], restored)
                        resp["choices"][0]["message"]["content"] = restored
                        return JSONResponse(resp, status_code=r.status_code)
                    except Exception as exc:
                        log(f"RESP parse ERR {exc}")
                        return Response(content=r.content, status_code=r.status_code,
                                        headers=dict(r.headers))

                out = [None] * n
                todo = []
                for i, c in enumerate(cached):
                    if c is not None:
                        out[i] = c
                    else:
                        todo.append(i)
                if not todo:
                    log(f"CACHE n={n} all_hit")
                    content = json.dumps(out, ensure_ascii=False)
                    return JSONResponse({
                        "id": "chatcmpl-proxy",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req.get("model", "zh-vi"),
                        "choices": [{"index": 0, "message": {"role": "assistant",
                                                            "content": content},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    })

                t0 = time.time()
                groups = [todo[i:i + 3] for i in range(0, len(todo), 3)]
                sem = asyncio.Semaphore(8)

                async def _run(group):
                    async with sem:
                        return await call_chunk(
                            client, headers, req,
                            [protected[i] for i in group],
                            [maps[i] for i in group])

                res_groups = await asyncio.gather(*[_run(g) for g in groups])
                for group, vals in zip(groups, res_groups):
                    for idx, val in zip(group, vals):
                        out[idx] = val
                        if (all(tag in val for tag in maps[idx].values())
                                and not is_echo(items[idx], val)
                                and val.strip() != items[idx].strip()):
                            cache_put(keys[idx], val)
                log(f"BATCH n={n} uncached={len(todo)} elapsed={time.time() - t0:.1f}s")
                content = json.dumps(out, ensure_ascii=False)
                return JSONResponse({
                    "id": "chatcmpl-proxy",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", "zh-vi"),
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                        "content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                })
        r = await client.request(request.method, url, content=body, headers=headers)
    return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))
