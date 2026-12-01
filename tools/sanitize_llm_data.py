#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Làm sạch H2/H3 cho ablation Qwen:
  - bỏ toàn bộ sản phẩm có trong eval_F_v2 (leak theo product_id)
  - chuẩn hoá về schema trainer (source_text, target_text, group, eff_tokens, split)
  - dedup cặp (source_text, target_text), gộp H2+H3, bỏ phần H3 trùng H2

Xuất: data/cleaned/H2H3_sanitized.parquet + .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H2 = ROOT / "data/cleaned/hf_huong1/data/LLM/tiki/descriptions/vi_to_zh/tiki_description_pairs_vi_zh.parquet"
H3 = ROOT / "data/cleaned/hf_huong1/data/LLM/tiki/descriptions/vi_to_zh_context/tiki_description_pairs_context_vi_zh.parquet"
OUT = ROOT / "data/cleaned/H2H3_sanitized.parquet"


def norm(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    src = (d.name_vi.fillna("").astype(str).str.strip() + ": " +
           d.gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": ").str.strip()
    tgt = (d.name_zh.fillna("").astype(str).str.strip() + ": " +
           d.gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": ").str.strip()
    out = pd.DataFrame({
        "pair_id": tag + ":" + d.pair_id.astype(str),
        "product_id": d.product_id.astype(str),
        "group": f"{tag}_attribute",
        "source_text": src,
        "target_text": tgt,
        "src_chars": src.str.len().astype(int),
        "tgt_chars": tgt.str.len().astype(int),
        "split": "train",
    })
    # xấp xỉ token Qwen: ~2 ký tự/token (Việt + Hán trộn)
    out["eff_tokens"] = np.maximum(1, (out.src_chars + out.tgt_chars) / 2.0)
    out = out[(out.source_text.str.strip() != "") & (out.target_text.str.strip() != "")]
    return out.reset_index(drop=True)


def main() -> None:
    ev = pd.read_parquet(ROOT / "data/cleaned/eval_F_v2.parquet")
    ev_pids = set(ev.product_id.astype(str))

    h2_raw = pd.read_parquet(H2)
    h3_raw = pd.read_parquet(H3)
    h2 = norm(h2_raw, "h2")
    h3 = norm(h3_raw, "h3")

    stats = {
        "H2_raw": int(len(h2)), "H3_raw": int(len(h3)),
    }
    h2 = h2[~h2.product_id.isin(ev_pids)]
    h3 = h3[~h3.product_id.isin(ev_pids)]
    stats["H2_after_leak_filter"] = int(len(h2))
    stats["H3_after_leak_filter"] = int(len(h3))

    h2 = h2.drop_duplicates(["source_text", "target_text"]).reset_index(drop=True)
    h3 = h3.drop_duplicates(["source_text", "target_text"]).reset_index(drop=True)
    stats["H2_after_dedup"] = int(len(h2))
    stats["H3_after_dedup"] = int(len(h3))

    h2_keys = set(zip(h2.source_text, h2.target_text))
    h3_new = h3[~pd.Series(list(zip(h3.source_text, h3.target_text))).isin(h2_keys)].reset_index(drop=True)
    stats["H3_new_vs_H2"] = int(len(h3_new))

    out = pd.concat([h2, h3_new], ignore_index=True)
    out = out.drop_duplicates(["source_text", "target_text"]).reset_index(drop=True)
    stats.update({
        "combined_rows": int(len(out)),
        "unique_products": int(out.product_id.nunique()),
        "eff_tokens_million": round(float(out.eff_tokens.sum()) / 1e6, 3),
        "group_counts": out.group.value_counts().to_dict(),
        "eval_products": int(len(ev_pids)),
    })
    out.to_parquet(OUT, index=False)
    (OUT.with_suffix(".json")).write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
