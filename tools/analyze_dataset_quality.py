#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Đo chất lượng/độ lặp của các bộ dữ liệu để viết phần Đánh giá & Khuyến nghị.

Chạy: python3 tools/analyze_dataset_quality.py
Xuất: reports/dataset_quality.json (+ in bảng markdown)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data/cleaned/hf_huong1/data/LLM"
TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹ0-9]+|[\u4e00-\u9fff]")


def toks(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def ngrams(t: list[str], n: int) -> list[tuple]:
    return [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]


def quality(df: pd.DataFrame, name: str) -> dict:
    src = df.source.fillna("").astype(str)
    tgt = df.target.fillna("").astype(str)
    src_toks = [toks(x) for x in src]
    tgt_toks = [toks(x) for x in tgt]
    all_tok = [t for row in src_toks for t in row] + [t for row in tgt_toks for t in row]
    n = len(all_tok)
    vocab = Counter(all_tok)
    bi = Counter(g for row in src_toks for g in ngrams(row, 2))
    tri = Counter(g for row in src_toks for g in ngrams(row, 3))
    tri_total = sum(tri.values())

    def within_rep(t_rows, k=3):
        vals = []
        for row in t_rows:
            if len(row) < k + 1:
                continue
            g = ngrams(row, k)
            vals.append(1.0 - len(set(g)) / len(g))
        return sum(vals) / len(vals) if vals else 0.0

    src_lens = src.str.len()
    tgt_lens = tgt.str.len()
    tok_lens = [len(t) for t in src_toks]
    dup_src = 1.0 - src.nunique() / max(1, len(src))
    top_src = Counter(src).most_common(5)
    return {
        "rows": int(len(df)),
        "tokens": int(n),
        "tokens_per_row_med": float(pd.Series(tok_lens).median()),
        "tokens_per_row_p95": float(pd.Series(tok_lens).quantile(0.95)),
        "src_chars_med": float(src_lens.median()),
        "tgt_chars_med": float(tgt_lens.median()),
        "vocab": int(len(vocab)),
        "ttr": float(len(vocab) / n) if n else 0.0,
        "hapax_ratio": float(sum(1 for c in vocab.values() if c == 1) / len(vocab)) if vocab else 0.0,
        "distinct_2": float(len(bi) / max(1, sum(bi.values()))),
        "distinct_3": float(len(tri) / max(1, tri_total)),
        "within_row_rep_3": within_rep(src_toks, 3),
        "rows_with_repeat_3": float(sum(
            1 for row in src_toks if len(row) >= 4 and len(ngrams(row, 3)) != len(set(ngrams(row, 3)))
        ) / max(1, len(src_toks))),
        "top_trigram_share": float(tri.most_common(1)[0][1] / tri_total) if tri_total else 0.0,
        "top_trigram": " ".join(tri.most_common(1)[0][0]) if tri else "",
        "dup_source_ratio": float(dup_src),
        "unique_sources": int(src.nunique()),
        "unique_pairs": int((src + "\t" + tgt).nunique()),
        "unique_source_tokens": int(sum(len(toks(s)) for s in src.unique())),
        "top_sources": [[s[:80], int(c)] for s, c in top_src],
    }


def main() -> None:
    ev = pd.read_parquet(ROOT / "data/cleaned/eval_F_v2.parquet")
    ev_pids = set(ev.product_id.astype(str))
    ev_src = set(ev.source.fillna("").astype(str).str.strip())

    sets = {
        "A_train": pd.read_parquet(ROOT / "data/cleaned/nllb_a_train.parquet"),
        "B_train_sub": pd.read_parquet(ROOT / "data/cleaned/nllb_b_subsample_train_4.27M.parquet"),
        "H1_1688_desc": pd.read_parquet(HF / "1688/descriptions/zh_to_vi/1688_description_pairs_zh_vi.parquet"),
        "H2_tiki_desc": pd.read_parquet(HF / "tiki/descriptions/vi_to_zh/tiki_description_pairs_vi_zh.parquet"),
        "H3_tiki_desc_ctx": pd.read_parquet(HF / "tiki/descriptions/vi_to_zh_context/tiki_description_pairs_context_vi_zh.parquet"),
    }

    res, filt = {}, {}
    for name, d in sets.items():
        if name.startswith("A") or name.startswith("B"):
            d = d.assign(direction="vi->zh",
                         source=d.source_text.astype(str), target=d.target_text.astype(str))
        elif name.startswith("H1"):
            d = d.assign(direction="zh->vi",
                         source=(d.name_zh.fillna("").astype(str).str.strip() + ": " +
                                 d.gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": "),
                         target=(d.name_vi.fillna("").astype(str).str.strip() + ": " +
                                 d.gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": "))
        else:
            d = d.assign(direction="vi->zh",
                         source=(d.name_vi.fillna("").astype(str).str.strip() + ": " +
                                 d.gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": "),
                         target=(d.name_zh.fillna("").astype(str).str.strip() + ": " +
                                 d.gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": "))
        d = d.reset_index(drop=True)
        res[name] = quality(d, name)
        if name.startswith("H"):
            pid = d.product_id.astype(str)
            hit_pid = pid.isin(ev_pids)
            hit_src = d.source.astype(str).str.strip().isin(ev_src)
            keep = ~hit_pid
            kept = d[keep].reset_index(drop=True)
            kp = (kept.source.astype(str) + "\t" + kept.target.astype(str)).nunique()
            kt = int(sum(len(toks(x)) for x in kept.source.astype(str).unique()))
            filt[name] = {
                "rows": int(len(d)),
                "rows_hit_eval_product": int(hit_pid.sum()),
                "rows_hit_eval_source": int(hit_src.sum()),
                "rows_after_product_filter": int(keep.sum()),
                "pct_removed": float(hit_pid.mean()),
                "tokens_after_filter": int(res[name]["tokens"] * keep.mean()),
                "unique_pairs_after_filter": int(kp),
                "unique_source_tokens_after_filter": kt,
                "quality_after_filter": quality(kept, name + "_filtered"),
            }

    # H2 vs H3: gần như trùng nhau?
    h2 = sets["H2_tiki_desc"].assign(
        source=(sets["H2_tiki_desc"].name_vi.fillna("").astype(str).str.strip() + ": " +
                sets["H2_tiki_desc"].gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": "),
        target=(sets["H2_tiki_desc"].name_zh.fillna("").astype(str).str.strip() + ": " +
                sets["H2_tiki_desc"].gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": "))
    h3 = sets["H3_tiki_desc_ctx"].assign(
        source=(sets["H3_tiki_desc_ctx"].name_vi.fillna("").astype(str).str.strip() + ": " +
                sets["H3_tiki_desc_ctx"].gia_tri_vi.fillna("").astype(str).str.strip()).str.strip(": "),
        target=(sets["H3_tiki_desc_ctx"].name_zh.fillna("").astype(str).str.strip() + ": " +
                sets["H3_tiki_desc_ctx"].gia_tri_zh.fillna("").astype(str).str.strip()).str.strip(": "))
    p2 = set(h2.source + "\t" + h2.target); p3 = set(h3.source + "\t" + h3.target)
    h23 = {"pairs_H2": len(p2), "pairs_H3": len(p3), "pairs_common": len(p2 & p3),
           "pct_H2_in_H3": len(p2 & p3) / max(1, len(p2)),
           "pct_H3_in_H2": len(p3 & p2) / max(1, len(p3))}

    out = {"sets": res, "filtered": filt, "h2_h3_overlap": h23}
    (ROOT / "reports/dataset_quality.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["rows", "tokens", "tokens_per_row_med", "src_chars_med", "vocab", "ttr",
            "distinct_2", "distinct_3", "within_row_rep_3", "rows_with_repeat_3",
            "dup_source_ratio"]
    print("| Bộ | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for name, m in res.items():
        vals = []
        for c in cols:
            v = m[c]
            vals.append(f"{v:,.4f}" if isinstance(v, float) else f"{v:,}")
        print(f"| {name} | " + " | ".join(vals) + " |")
    print("\n== H2/H3 sau lọc product trùng eval ==")
    for name, f in filt.items():
        print(f"{name}: rows {f['rows']:,} -> {f['rows_after_product_filter']:,} "
              f"(bỏ {f['rows_hit_eval_product']:,} = {f['pct_removed']*100:.2f}%), "
              f"token ~{f['tokens_after_filter']:,}, "
              f"distinct_3 {f['quality_after_filter']['distinct_3']:.4f}")


if __name__ == "__main__":
    main()
