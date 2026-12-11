#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engine API 60 RPM: 2 account (NTQ/TNA), mỗi account 30 RPM (2.1 s/request).

Dùng chung cho các chiến lược API. Hỗ trợ checkpoint/resume theo pair_id.
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"


def env_value(key: str, default: str = "") -> str:
    if os.environ.get(key):
        return os.environ[key]
    if not ENV.exists():
        return default
    text = ENV.read_text(encoding="utf-8", errors="ignore")
    m = re.search(rf"^{re.escape(key)}\s*=\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else default


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(path)


def call_api(client: OpenAI, model: str, prompt: str, max_tokens: int,
             extra_body: dict | None = None) -> dict:
    last = None
    for attempt in range(5):
        try:
            kw = dict(model=model, messages=[{"role": "user", "content": prompt}],
                      temperature=0.2, max_tokens=max_tokens)
            if extra_body:
                kw["extra_body"] = extra_body
            r = client.chat.completions.create(**kw)
            text = (r.choices[0].message.content or "").strip()
            return {"text": text, "finish_reason": r.choices[0].finish_reason,
                    "completion_tokens": int(getattr(r.usage, "completion_tokens", 0) or 0)}
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            if getattr(e, "status_code", None) == 429:
                log("429 -> sleep 10s")
                time.sleep(10)
            else:
                time.sleep(3)
    return {"text": "", "finish_reason": "error", "error": last or "unknown"}


def _worker(name: str, key: str, base_url: str, rows: pd.DataFrame, ckpt: Path,
            model: str, prompt_fn, max_tokens: int, extra_body: dict | None,
            min_interval: float, ckpt_every: int) -> list[dict]:
    if ckpt.exists():
        old = pd.read_parquet(ckpt)
        done = set(old.pair_id.astype(str))
        out = old.to_dict("records")
        log(f"{name}: resume {len(out)}")
    else:
        done, out = set(), []
    todo = rows[~rows.pair_id.astype(str).isin(done)].reset_index(drop=True)
    log(f"{name}: {len(todo)}/{len(rows)} cần xử lý")
    client = OpenAI(base_url=base_url, api_key=key, timeout=180, max_retries=0)
    last = 0.0
    for j, row in enumerate(todo.itertuples(index=False)):
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()
        t0 = time.time()
        res = call_api(client, model, prompt_fn(row), max_tokens, extra_body)
        res.update({"pair_id": str(row.pair_id), "model": model, "account": name,
                    "latency_s": round(time.time() - t0, 2)})
        out.append(res)
        if len(out) % ckpt_every == 0:
            atomic_parquet(out, ckpt)
            log(f"{name}: checkpoint {len(out)}/{len(rows)}")
        if (j + 1) % 100 == 0:
            log(f"{name}: {j+1}/{len(todo)}")
    atomic_parquet(out, ckpt)
    log(f"{name}: done {len(out)}")
    return out


def run_two_accounts(rows: pd.DataFrame, ckpt_ntq: Path, ckpt_tna: Path,
                     model: str, prompt_fn, max_tokens: int = 2048,
                     min_interval: float = 2.1, ckpt_every: int = 500,
                     extra_body: dict | None = None) -> list[dict]:
    base_url = env_value("AMD_BASE_URL")
    keys = {"NTQ": env_value("AMD_API_KEY_NTQ"), "TNA": env_value("AMD_API_KEY_TNA")}
    if not base_url or not all(keys.values()):
        raise RuntimeError("Thiếu AMD_BASE_URL / AMD_API_KEY_NTQ / AMD_API_KEY_TNA")
    half = (len(rows) + 1) // 2
    parts = {"NTQ": rows.iloc[:half].copy(), "TNA": rows.iloc[half:].copy()}
    ckpts = {"NTQ": ckpt_ntq, "TNA": ckpt_tna}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_worker, n, keys[n], base_url, parts[n], ckpts[n],
                          model, prompt_fn, max_tokens, extra_body,
                          min_interval, ckpt_every) for n in ("NTQ", "TNA")]
        out = []
        for f in as_completed(futs):
            out.extend(f.result())
    return out
