#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tạo "Siêu Eval Set" bằng 2 account API AMD (OpenAI-compatible).

- 231 dòng eval 1688 zh->vi, chia 115/116 cho 2 key.
- 2 worker song song, mỗi worker tuần tự + rate-limit >= 2.1s/request.
- 429 -> sleep 10s và retry.
- Output: data/cleaned/eval_1688_super_vi.parquet
"""
from __future__ import annotations

import argparse
import json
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
    # ưu tiên biến môi trường, sau đó .env (chấp nhận khoảng trắng quanh '=')
    if os.environ.get(key):
        return os.environ[key]
    if not ENV.exists():
        return default
    text = ENV.read_text(encoding="utf-8", errors="ignore")
    m = re.search(rf"^{re.escape(key)}\s*=\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else default


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def translate_one(client: OpenAI, model: str, source: str, max_tokens: int) -> dict:
    prompt = ("Bạn là chuyên gia dịch thuật Trung-Việt. Hãy dịch đoạn văn bản tiếng Trung "
              "sau sang tiếng Việt (giữ nguyên văn phong mô tả sản phẩm thương mại điện tử): "
              f"{source}")
    last_err = None
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            text = (r.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError(f"empty content finish={r.choices[0].finish_reason}")
            return {"target": text, "finish_reason": r.choices[0].finish_reason,
                    "completion_tokens": int(getattr(r.usage, "completion_tokens", 0) or 0)}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            status = getattr(e, "status_code", None)
            if status == 429:
                log(f"429 rate limit -> sleep 10s (attempt {attempt+1})")
                time.sleep(10)
            else:
                time.sleep(3)
    return {"target": "", "finish_reason": "error", "error": last_err or "unknown"}


def worker(name: str, key: str, base_url: str, model: str, rows: pd.DataFrame,
           min_interval: float, max_tokens: int) -> list[dict]:
    client = OpenAI(base_url=base_url, api_key=key, timeout=180, max_retries=0)
    out = []
    last = 0.0
    for j, row in enumerate(rows.itertuples(index=False)):
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()
        t0 = time.time()
        res = translate_one(client, model, str(row.source), max_tokens)
        res.update({
            "eval_id": str(row.eval_id), "dataset": row.dataset,
            "pair_type": row.pair_type, "stratum": row.stratum,
            "product_id": str(row.product_id), "source": row.source,
            "reference": row.reference, "max_new": int(row.max_new),
            "model": model, "account": name, "latency_s": round(time.time() - t0, 2),
        })
        out.append(res)
        if (j + 1) % 10 == 0:
            log(f"{name}: {j+1}/{len(rows)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(ROOT / "data/cleaned/eval_1688_zh_vi.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/cleaned/eval_1688_super_vi.parquet"))
    ap.add_argument("--model", default=env_value("AMD_MODEL", "Qwen3.8-27B"))
    ap.add_argument("--min-interval", type=float, default=2.1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    base_url = env_value("AMD_BASE_URL")
    keys = {
        "NTQ": env_value("AMD_API_KEY_NTQ"),
        "TNA": env_value("AMD_API_KEY_TNA"),
    }
    if not base_url or not all(keys.values()):
        raise SystemExit("Thiếu AMD_BASE_URL / AMD_API_KEY_NTQ / AMD_API_KEY_TNA trong .env")
    ev = pd.read_parquet(args.eval).reset_index(drop=True)
    ev["eval_id"] = ev.eval_id.astype(str)
    n = len(ev)
    split = (n + 1) // 2
    parts = {"NTQ": ev.iloc[:split].copy(), "TNA": ev.iloc[split:].copy()}
    log(f"eval={n} | NTQ={len(parts['NTQ'])} | TNA={len(parts['TNA'])} | model={args.model}")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(worker, name, keys[name], base_url, args.model,
                          parts[name], args.min_interval, args.max_tokens)
                for name in ("NTQ", "TNA")]
        for fut in as_completed(futs):
            results.extend(fut.result())
    elapsed = time.time() - t0

    df = pd.DataFrame(results)
    order = {eid: i for i, eid in enumerate(ev.eval_id)}
    df["_ord"] = df.eval_id.map(order)
    df = df.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
    cols = ["eval_id", "dataset", "pair_type", "stratum", "product_id",
            "source", "reference", "target", "max_new", "model", "account",
            "latency_s", "finish_reason", "completion_tokens"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    ok = int((df.target.fillna("").astype(str).str.strip() != "").sum())
    errors = df[df.target.fillna("").astype(str).str.strip() == ""].to_dict("records")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/api_super_eval_errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE rows={len(df)} success={ok} fail={len(df)-ok} time={elapsed/60:.2f} min")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
