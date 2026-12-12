#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chấm điểm chất lượng tiếng Việt của H1 bằng Qwen3.8-27B (2 account, 2.1s/request).

- Sample 5.000 dòng H1 (seed 42), chia 2.500 mỗi key.
- Checkpoint mỗi 500 dòng/account:
    data/cleaned/H1_score_checkpoint_ntq.parquet
    data/cleaned/H1_score_checkpoint_tna.parquet
- Kết quả cuối: data/cleaned/H1_scored_5000.parquet
- Báo cáo: reports/H1_SCORE_REPORT.md + .json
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
PROMPT = ("Bạn là chuyên gia ngôn ngữ học. Đánh giá chất lượng câu tiếng Việt sau trong "
          "ngữ cảnh mô tả sản phẩm thương mại điện tử. Điểm từ 1 (kém) đến 5 (xuất sắc). "
          "CHỈ TRẢ VỀ DUY NHẤT 1 CON SỐ: {target}")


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


def parse_score(text: str) -> int | None:
    text = (text or "").strip()
    m = re.search(r"\b([1-5])\b", text)
    return int(m.group(1)) if m else None


def score_one(client: OpenAI, model: str, target: str) -> dict:
    last_err = None
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.format(target=target)}],
                temperature=0,
                max_tokens=16,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            raw = (r.choices[0].message.content or "").strip()
            score = parse_score(raw)
            if score is None:
                raise RuntimeError(f"unparseable score={raw!r}")
            return {"score": score, "raw_response": raw,
                    "finish_reason": r.choices[0].finish_reason,
                    "completion_tokens": int(getattr(r.usage, "completion_tokens", 0) or 0)}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            status = getattr(e, "status_code", None)
            if status == 429:
                log("429 rate limit -> sleep 10s")
                time.sleep(10)
            else:
                time.sleep(3)
    return {"score": None, "raw_response": "", "finish_reason": "error", "error": last_err}


def worker(name: str, key: str, base_url: str, model: str, rows: pd.DataFrame,
           ckpt: Path, min_interval: float) -> list[dict]:
    if ckpt.exists():
        old = pd.read_parquet(ckpt)
        done = set(old.pair_id.astype(str))
        out = old.to_dict("records")
        log(f"{name}: resume {len(out)} dòng từ {ckpt.name}")
    else:
        done, out = set(), []
    todo = rows[~rows.pair_id.astype(str).isin(done)].reset_index(drop=True)
    log(f"{name}: {len(todo)} dòng cần chấm / {len(rows)}")

    client = OpenAI(base_url=base_url, api_key=key, timeout=120, max_retries=0)
    last = 0.0
    for j, row in enumerate(todo.itertuples(index=False)):
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()
        t0 = time.time()
        res = score_one(client, model, str(row.target))
        res.update({
            "pair_id": str(row.pair_id), "product_id": str(row.product_id),
            "source": row.source, "target": row.target,
            "model": model, "account": name,
            "latency_s": round(time.time() - t0, 2),
        })
        out.append(res)
        if len(out) % 500 == 0:
            atomic_parquet(out, ckpt)
            log(f"{name}: checkpoint {len(out)}/{len(rows)} -> {ckpt.name}")
        if (j + 1) % 100 == 0:
            log(f"{name}: {j+1}/{len(todo)}")
    atomic_parquet(out, ckpt)
    log(f"{name}: done {len(out)}/{len(rows)}")
    return out


def report(df: pd.DataFrame) -> dict:
    ok = df[df.score.notna()].copy()
    dist = {int(k): int(v) for k, v in ok.score.value_counts().sort_index().items()}
    pct = float((ok.score >= 4).mean()) if len(ok) else 0.0
    stats = {
        "rows": int(len(df)), "scored": int(len(ok)), "fail": int(df.score.isna().sum()),
        "pct_score_ge4": round(100 * pct, 2),
        "score_distribution": dist,
        "by_account": {k: int((ok.account == k).sum()) for k in ok.account.unique()},
        "latency_mean_s": round(float(df.latency_s.mean()), 2) if len(df) else 0,
    }
    md = ["# H1 — Chấm chất lượng tiếng Việt bằng Qwen3.8-27B", "",
          f"- Sample: **{len(df)}** dòng (seed 42)",
          f"- Chấm thành công: **{len(ok)}** / {len(df)}",
          f"- **Điểm ≥ 4: {stats['pct_score_ge4']:.2f}%**", "",
          "## Phân bố điểm", "", "| Điểm | Số câu |", "|---:|---:|"]
    for s in (1, 2, 3, 4, 5):
        md.append(f"| {s} | {dist.get(s, 0)} |")
    md += ["", f"- Latency trung bình: {stats['latency_mean_s']} s",
           f"- Theo account: {stats['by_account']}", "",
           "Nguồn: `data/cleaned/H1_clean_zh_vi.parquet` (mẫu 5.000 dòng, seed 42).", ""]
    (ROOT / "reports/H1_SCORE_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "reports/H1_SCORE_REPORT.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/cleaned/H1_clean_zh_vi.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/cleaned/H1_scored_5000.parquet"))
    ap.add_argument("--sample-out", default=str(ROOT / "data/cleaned/H1_score_sample_5000.parquet"))
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--min-interval", type=float, default=2.1)
    args = ap.parse_args()

    base_url = env_value("AMD_BASE_URL")
    keys = {"NTQ": env_value("AMD_API_KEY_NTQ"), "TNA": env_value("AMD_API_KEY_TNA")}
    if not base_url or not all(keys.values()):
        raise SystemExit("Thiếu AMD_BASE_URL / AMD_API_KEY_NTQ / AMD_API_KEY_TNA")

    df = pd.read_parquet(args.input)
    df["pair_id"] = df.pair_id.astype(str)
    if df.pair_id.duplicated().any():
        raise SystemExit("pair_id bị trùng; cần key khác")
    sample = df.sample(n=min(args.n, len(df)), random_state=42).reset_index(drop=True)
    sample.to_parquet(args.sample_out, index=False)
    half = len(sample) // 2
    parts = {"NTQ": sample.iloc[:half].copy(), "TNA": sample.iloc[half:].copy()}
    ckpts = {
        "NTQ": ROOT / "data/cleaned/H1_score_checkpoint_ntq.parquet",
        "TNA": ROOT / "data/cleaned/H1_score_checkpoint_tna.parquet",
    }
    log(f"sample={len(sample)} | NTQ={len(parts['NTQ'])} | TNA={len(parts['TNA'])} | model={args.model}")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(worker, name, keys[name], base_url, args.model,
                          parts[name], ckpts[name], args.min_interval)
                for name in ("NTQ", "TNA")]
        for fut in as_completed(futs):
            results.extend(fut.result())
    elapsed = time.time() - t0

    out = pd.DataFrame(results)
    out = out.drop_duplicates("pair_id").reset_index(drop=True)
    out.to_parquet(args.out, index=False)
    stats = report(out)
    stats["elapsed_min"] = round(elapsed / 60, 2)
    (ROOT / "reports/H1_SCORE_REPORT.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE {stats}")


if __name__ == "__main__":
    main()
