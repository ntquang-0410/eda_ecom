#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chuẩn bị dữ liệu zh→vi: đảo A/B, làm sạch H1, gộp Master.

Chỉ CPU. Chạy tại /content/eda_ecom.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/cleaned"
REPORTS = ROOT / "reports"
H1_REMOTE = "data/LLM/1688/descriptions/zh_to_vi/1688_description_pairs_zh_vi.parquet"
H1_LOCAL = CLEAN / "hf_huong1" / H1_REMOTE

CJK = re.compile(r"[\u4e00-\u9fff]")
VI = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def log(msg: str) -> None:
    print(msg, flush=True)


def hf_token() -> str:
    p = ROOT / ".env"
    if not p.exists():
        return os.environ.get("HF_TOKEN", "")
    text = p.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"^HF_TOKEN\s*=\s*(.+)$", text, re.M)
    return (m.group(1).strip() if m else os.environ.get("HF_TOKEN", ""))


def ensure_h1() -> Path:
    if H1_LOCAL.exists():
        log(f"[H1] dùng local: {H1_LOCAL} ({H1_LOCAL.stat().st_size/1e6:.1f} MB)")
        return H1_LOCAL
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("ntquang0410/zh-vie_ecom", H1_REMOTE,
                        repo_type="dataset", token=hf_token(),
                        local_dir=str(CLEAN / "hf_huong1"))
    log(f"[H1] đã tải HF: {p}")
    return Path(p)


def swap_ab(path: Path, out: Path, tag: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["source"] = d["target_text"].fillna("").astype(str).str.strip()
    d["target"] = d["source_text"].fillna("").astype(str).str.strip()
    d["source_text"] = d["source"]
    d["target_text"] = d["target"]
    for a, b in (("src_chars", "tgt_chars"), ("src_len", "tgt_len"),
                 ("source_raw", "target_raw")):
        if a in d.columns and b in d.columns:
            d[a], d[b] = d[b].copy(), d[a].copy()
    # Các cột chẩn đoán cũ được tính cho chiều vi->zh; bỏ để tránh hiểu nhầm.
    stale = [c for c in ("cjk", "cjk_ratio", "vi", "vi_ratio", "ratio") if c in d.columns]
    if stale:
        d = d.drop(columns=stale)
    d["data_source"] = tag
    d["direction"] = "zh->vi"
    d = d[(d.source.str.len() > 0) & (d.target.str.len() > 0)].reset_index(drop=True)
    d.to_parquet(out, index=False)
    log(f"[{tag}] {len(d):,} dòng -> {out}")
    return d


def clean_h1() -> tuple[pd.DataFrame, dict]:
    raw_path = ensure_h1()
    raw = pd.read_parquet(raw_path)
    d = pd.DataFrame({
        "pair_id": "h1:" + raw.pair_id.astype(str),
        "product_id": raw.product_id.astype(str),
        "domain": "1688",
        "pair_type": "description",
        "group": "1688_description",
        "split": "train",
        "category": raw.category.astype(str) if "category" in raw else "",
        "do_tin_cay": raw.do_tin_cay.astype(str) if "do_tin_cay" in raw else "",
        "nguon_ban_dich": raw.nguon_ban_dich.astype(str) if "nguon_ban_dich" in raw else "",
    })
    d["source"] = (raw.name_zh.fillna("").astype(str).str.strip() + ": " +
                   raw.gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": ").str.strip()
    d["target"] = (raw.name_vi.fillna("").astype(str).str.strip() + ": " +
                   raw.gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": ").str.strip()
    d["source_text"] = d["source"]
    d["target_text"] = d["target"]
    d["origin"] = "h1"
    d["data_source"] = "H1"
    d["direction"] = "zh->vi"
    d["src_chars"] = d.source.str.len().astype(int)
    d["tgt_chars"] = d.target.str.len().astype(int)
    d["src_len"] = d.src_chars
    d["tgt_len"] = d.tgt_chars
    # xấp xỉ token Qwen: ~2 ký tự/token; đủ cho sampling
    d["tokens_est"] = (d.src_chars + d.tgt_chars) / 2.0
    d["eff_tokens"] = d.tokens_est
    stats = {"raw_rows": int(len(d))}

    d = d.drop_duplicates(["source", "target"]).reset_index(drop=True)
    stats["after_dedup"] = int(len(d))

    d = d[(d.src_chars >= 10) & (d.tgt_chars >= 10)].reset_index(drop=True)
    stats["after_len10"] = int(len(d))

    ev = pd.read_parquet(CLEAN / "eval_F_v2.parquet")
    ev_pids = set(ev.product_id.astype(str))
    hit = d.product_id.isin(ev_pids)
    stats["eval_product_rows_removed"] = int(hit.sum())
    stats["eval_products_removed"] = int(d.loc[hit, "product_id"].nunique())
    d = d[~hit].reset_index(drop=True)
    stats["final_rows"] = int(len(d))
    stats["unique_products"] = int(d.product_id.nunique())
    stats["unique_pairs"] = int((d.source + "\t" + d.target).nunique())
    stats["eff_tokens_million"] = round(float(d.eff_tokens.sum()) / 1e6, 3)
    out = CLEAN / "H1_clean_zh_vi.parquet"
    d.to_parquet(out, index=False)
    log(f"[H1] raw {stats['raw_rows']:,} -> dedup {stats['after_dedup']:,} "
        f"-> len>=10 {stats['after_len10']:,} -> bỏ eval {stats['eval_product_rows_removed']:,} "
        f"-> còn {stats['final_rows']:,}; {stats['unique_products']:,} sản phẩm")
    return d, stats


def describe(df: pd.DataFrame) -> dict:
    def dist(s: pd.Series) -> dict:
        return {"min": int(s.min()), "p25": float(s.quantile(.25)),
                "median": float(s.median()), "p75": float(s.quantile(.75)),
                "p95": float(s.quantile(.95)), "max": int(s.max()),
                "mean": round(float(s.mean()), 2)}
    return {
        "rows": int(len(df)),
        "source_chars": dist(df.src_chars),
        "target_chars": dist(df.tgt_chars),
        "tokens_est_million": round(float(df.tokens_est.sum()) / 1e6, 3),
        "tokens_est_median": float(df.tokens_est.median()),
        "by_data_source": df.data_source.value_counts().to_dict(),
        "by_group": df.group.value_counts().to_dict() if "group" in df else {},
        "by_pair_type": df.pair_type.value_counts().to_dict() if "pair_type" in df else {},
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    log("=== BƯỚC 1: đảo chiều A/B ===")
    a = swap_ab(CLEAN / "nllb_a_train.parquet", CLEAN / "A_train_zh_vi.parquet", "A")
    b = swap_ab(CLEAN / "nllb_b_subsample_train_4.27M.parquet",
                CLEAN / "B_train_zh_vi.parquet", "B")

    log("\n=== BƯỚC 2: làm sạch H1 ===")
    h1, h1_stats = clean_h1()

    log("\n=== BƯỚC 3: gộp Master ===")
    common = [c for c in a.columns if c in h1.columns]
    # giữ toàn bộ cột A, thêm cột H1 còn thiếu
    master = pd.concat([a, h1], ignore_index=True, sort=False)
    before = len(master)
    master = master.drop_duplicates(["source", "target"]).reset_index(drop=True)
    dup_removed = before - len(master)
    master = master.sample(frac=1.0, random_state=42).reset_index(drop=True)
    out = CLEAN / "Master_train_zh_vi.parquet"
    master.to_parquet(out, index=False)
    desc = describe(master)
    log(f"[Master] {len(master):,} dòng (bỏ {dup_removed:,} trùng cross-set) -> {out}")
    log(json.dumps(desc, ensure_ascii=False, indent=2))

    report = {
        "A_train_zh_vi": describe(a),
        "B_train_zh_vi": describe(b),
        "H1_clean_zh_vi": h1_stats,
        "Master_train_zh_vi": {**desc, "cross_set_duplicates_removed": int(dup_removed)},
        "files": {
            "A": "data/cleaned/A_train_zh_vi.parquet",
            "B": "data/cleaned/B_train_zh_vi.parquet",
            "H1": "data/cleaned/H1_clean_zh_vi.parquet",
            "Master": "data/cleaned/Master_train_zh_vi.parquet",
        },
    }
    (REPORTS / "zh_vi_data_prep.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# Chuẩn bị dữ liệu zh→vi", "",
          "## 1. Đảo chiều A/B", "",
          f"- A: **{len(a):,}** dòng → `A_train_zh_vi.parquet`",
          f"- B: **{len(b):,}** dòng → `B_train_zh_vi.parquet`", "",
          "## 2. H1 sạch", "",
          "| Bước | Dòng |", "|---|---:|",
          f"| Raw | {h1_stats['raw_rows']:,} |",
          f"| Sau drop_duplicates | {h1_stats['after_dedup']:,} |",
          f"| Sau lọc len ≥10 | {h1_stats['after_len10']:,} |",
          f"| Bỏ sản phẩm trùng eval | -{h1_stats['eval_product_rows_removed']:,} "
          f"({h1_stats['eval_products_removed']} sản phẩm) |",
          f"| **Còn lại** | **{h1_stats['final_rows']:,}** |", "",
          f"- Unique products: {h1_stats['unique_products']:,}",
          f"- Unique pairs: {h1_stats['unique_pairs']:,}",
          f"- Token xấp xỉ: {h1_stats['eff_tokens_million']:.3f}M", "",
          "## 3. Master", "",
          f"- Tổng dòng: **{len(master):,}**",
          f"- Bỏ trùng cross-set: {dup_removed:,}",
          f"- Phân bố nguồn: `{desc['by_data_source']}`",
          f"- Token xấp xỉ: **{desc['tokens_est_million']:.3f}M**", "",
          "| Độ dài | min | p25 | median | p75 | p95 | max |",
          "|---|---:|---:|---:|---:|---:|---:|",
          "| source chars | {min} | {p25:.0f} | {median:.0f} | {p75:.0f} | {p95:.0f} | {max} |".format(**desc['source_chars']),
          "| target chars | {min} | {p25:.0f} | {median:.0f} | {p75:.0f} | {p95:.0f} | {max} |".format(**desc['target_chars']),
          "", "Phân bố group:", "", "```json",
          json.dumps(desc['by_group'], ensure_ascii=False, indent=2), "```", ""]
    (REPORTS / "ZH_VI_DATA_PREP.md").write_text("\n".join(md), encoding="utf-8")
    log(f"\nwrote {REPORTS/'zh_vi_data_prep.json'} và {REPORTS/'ZH_VI_DATA_PREP.md'}")


if __name__ == "__main__":
    main()
