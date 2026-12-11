#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Back-translate các câu H1 có score >= 4 (vi->zh) bằng DeepSeek-V4-Flash,
sau đó gộp với A_train gốc (vi->zh) thành Master_train_vi_zh_v2.parquet.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from api_processor_60rpm import run_two_accounts

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ("Bạn là chuyên gia dịch thuật Việt-Trung. Hãy dịch đoạn văn bản tiếng Việt sau "
          "sang tiếng Trung (giữ nguyên văn phong mô tả sản phẩm thương mại điện tử): {text}")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for(path: Path, timeout_h: float = 5.0) -> None:
    t0 = time.time()
    while not path.exists():
        if (time.time() - t0) / 3600 > timeout_h:
            raise SystemExit(f"timeout chờ {path}")
        log(f"chờ {path.name}...")
        time.sleep(300)


def build_master(aug: pd.DataFrame) -> pd.DataFrame:
    # A_train_zh_vi có source=Trung, target=Việt (zh->vi). Master v2 là vi->zh
    # nên đảo cột: source=tiếng Việt (target_text), target=tiếng Trung (source_text).
    a = pd.read_parquet(ROOT / "data/cleaned/A_train_zh_vi.parquet").copy()
    a["source"] = a.target_text.fillna("").astype(str).str.strip()
    a["target"] = a.source_text.fillna("").astype(str).str.strip()
    a["data_source"] = "A"
    a["src_chars"] = a.source.str.len().astype(int)
    a["tgt_chars"] = a.target.str.len().astype(int)
    a["src_len"] = a.src_chars
    a["tgt_len"] = a.tgt_chars
    a["tokens_est"] = a.eff_tokens
    keep_a = ["pair_id", "product_id", "group", "split", "source", "target",
              "source_text", "target_text", "eff_tokens", "tokens_est",
              "src_chars", "tgt_chars", "src_len", "tgt_len", "data_source"]
    a = a[[c for c in keep_a if c in a.columns]]

    h = aug.copy()
    h["source"] = h.source_vi.astype(str).str.strip()
    h["target"] = h.target_zh.astype(str).str.strip()
    h["source_text"] = h.source
    h["target_text"] = h.target
    h["group"] = "1688_description"
    h["split"] = "train"
    h["src_chars"] = h.source.str.len().astype(int)
    h["tgt_chars"] = h.target.str.len().astype(int)
    h["src_len"] = h.src_chars
    h["tgt_len"] = h.tgt_chars
    h["tokens_est"] = (h.src_chars + h.tgt_chars) / 2.0
    h["eff_tokens"] = h.tokens_est
    h["data_source"] = "H1_aug"
    h = h[keep_a]

    m = pd.concat([a, h], ignore_index=True, sort=False)
    m = m[(m.source.str.len() > 0) & (m.target.str.len() > 0)]
    m = m.drop_duplicates(["source", "target"]).reset_index(drop=True)
    m = m.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(ROOT / "data/cleaned/H1_scored_5000.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/cleaned/H1_vi_zh_augmented.parquet"))
    ap.add_argument("--master", default=str(ROOT / "data/cleaned/Master_train_vi_zh_v2.parquet"))
    ap.add_argument("--model", default="DeepSeek-V4-Flash")
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    wait_for(Path(args.scored))
    scored = pd.read_parquet(args.scored)
    hi = scored[(scored.score.notna()) & (scored.score >= 4)].copy()
    hi = hi.head(args.limit).reset_index(drop=True)
    hi["pair_id"] = hi.pair_id.astype(str)
    log(f"H1 score>=4: {len(hi)} dòng (từ {len(scored)} đã chấm)")

    rows = hi[["pair_id", "product_id", "target", "source", "score"]].copy()
    rows = rows.rename(columns={"target": "source_vi", "source": "original_zh"})
    def prompt_fn(row):
        return PROMPT.format(text=str(row.source_vi))

    out = run_two_accounts(
        rows, ROOT / "data/cleaned/H1_backtrans_checkpoint_ntq.parquet",
        ROOT / "data/cleaned/H1_backtrans_checkpoint_tna.parquet",
        model=args.model, prompt_fn=prompt_fn, max_tokens=2048,
        min_interval=2.1, ckpt_every=500,
    )
    df = pd.DataFrame(out).drop_duplicates("pair_id")
    # ghép lại metadata
    meta = rows.set_index("pair_id")
    df["product_id"] = df.pair_id.map(meta.product_id)
    df["source_vi"] = df.pair_id.map(meta.source_vi)
    df["original_zh"] = df.pair_id.map(meta.original_zh)
    df["score"] = df.pair_id.map(meta.score)
    df["target_zh"] = df.text
    df = df[["pair_id", "product_id", "source_vi", "target_zh", "original_zh", "score",
             "model", "account", "latency_s", "finish_reason", "completion_tokens"]]
    df.to_parquet(args.out, index=False)
    ok = int(df.target_zh.fillna("").astype(str).str.strip().ne("").sum())
    log(f"back-translate: {ok}/{len(df)} thành công -> {args.out}")

    master = build_master(df[df.target_zh.fillna("").astype(str).str.strip().ne("")])
    master.to_parquet(args.master, index=False)
    stats = {
        "h1_scored": int(len(scored)), "h1_score_ge4": int(len(hi)),
        "backtranslated": int(len(df)), "success": ok,
        "master_rows": int(len(master)),
        "master_by_source": master.data_source.value_counts().to_dict(),
        "master_tokens_million": round(float(master.eff_tokens.sum()) / 1e6, 3),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/H1_BACKTRANSLATE_REPORT.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# H1 Back-translate + Master vi→zh v2", "",
          f"- H1 đã chấm: {stats['h1_scored']}",
          f"- H1 score ≥4: **{stats['h1_score_ge4']}**",
          f"- Back-translate thành công: **{ok}/{len(df)}**",
          f"- Master vi→zh v2: **{stats['master_rows']:,}** dòng",
          f"- Nguồn: `{stats['master_by_source']}`",
          f"- Token xấp xỉ: **{stats['master_tokens_million']:.3f}M**", "",
          "Model back-translate: `DeepSeek-V4-Flash`; prompt Việt→Trung, giữ văn phong TMĐT.", ""]
    (ROOT / "reports/H1_BACKTRANSLATE_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    log(f"stats {stats}")


if __name__ == "__main__":
    main()
