#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""So sánh thống nhất các bộ dữ liệu (A, B-subsample, Hướng 1/2/3 từ HF).

Đầu ra:
  reports/dataset_comparison.json
  reports/DATASET_COMPARISON_REPORT.md

Chạy: python3 tools/evaluate_datasets_unified.py [--tokenize]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data/cleaned/hf_huong1/data/LLM"
CJK = re.compile(r"[\u4e00-\u9fff]")
VI = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def load_units(path: str, name: str, direction: str = "vi->zh") -> pd.DataFrame:
    d = pd.read_parquet(path)
    return pd.DataFrame({
        "dataset": name, "direction": direction,
        "pair_id": d.pair_id.astype(str), "product_id": d.product_id.astype(str),
        "domain": d.group.astype(str).str.split("_").str[0],
        "unit_type": d.group.astype(str).str.split("_").str[-1],
        "source": d.source_text.astype(str), "target": d.target_text.astype(str),
        "tokens_est": d.eff_tokens.astype(float),
        "confidence": None,
    })


def load_pairs(path: Path, name: str, direction: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    if direction == "zh->vi":
        s_name, s_val, t_name, t_val = "name_zh", "gia_tri_zh", "name_vi", "gia_tri_vi"
    else:
        s_name, s_val, t_name, t_val = "name_vi", "gia_tri_vi", "name_zh", "gia_tri_zh"
    def join(n, v):
        n = d[n].fillna("").astype(str).str.strip()
        v = d[v].fillna("").astype(str).str.strip()
        return (n + ": " + v).where(n.ne(""), v)
    return pd.DataFrame({
        "dataset": name, "direction": direction,
        "pair_id": d.pair_id.astype(str), "product_id": d.product_id.astype(str),
        "domain": d.category.astype(str) if "category" in d else "unknown",
        "unit_type": "attribute",
        "source": join(s_name, s_val), "target": join(t_name, t_val),
        "tokens_est": float("nan"),
        "confidence": d.do_tin_cay.astype(str) if "do_tin_cay" in d else None,
    })


def metrics(df: pd.DataFrame, tokenizer=None) -> dict:
    src, tgt = df.source, df.target
    sl, tl = src.str.len(), tgt.str.len()
    out = {
        "rows": int(len(df)),
        "products": int(df.product_id.nunique()),
        "direction": df.direction.iloc[0] if len(df) else "",
        "domains": df.domain.value_counts().to_dict(),
        "src_chars": int(sl.sum()), "tgt_chars": int(tl.sum()),
        "src_med": float(sl.median()), "src_p95": float(sl.quantile(0.95)),
        "tgt_med": float(tl.median()), "tgt_p95": float(tl.quantile(0.95)),
        "empty": int((src.str.strip().eq("") | tgt.str.strip().eq("")).sum()),
        "dup_source": int(src.duplicated().sum()),
        "cjk_src": float(src.map(lambda x: bool(CJK.search(x))).mean()),
        "cjk_tgt": float(tgt.map(lambda x: bool(CJK.search(x))).mean()),
        "vi_src": float(src.map(lambda x: bool(VI.search(x))).mean()),
        "vi_tgt": float(tgt.map(lambda x: bool(VI.search(x))).mean()),
    }
    if df.confidence is not None and df.confidence.notna().any():
        out["confidence"] = df.confidence.value_counts().to_dict()
    if tokenizer is not None:
        def tok_sum(texts):
            total = 0
            for i in range(0, len(texts), 2000):
                enc = tokenizer(list(texts[i:i + 2000]), add_special_tokens=False)
                total += sum(len(x) for x in enc["input_ids"])
            return total
        out["src_tokens"] = tok_sum(src.tolist())
        out["tgt_tokens"] = tok_sum(tgt.tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenize", action="store_true")
    args = ap.parse_args()

    sets = [
        load_units(ROOT / "data/cleaned/nllb_a_train.parquet", "A_train (vi->zh, title+attribute)"),
        load_units(ROOT / "data/cleaned/nllb_b_subsample_train_4.27M.parquet", "B_train_sub (vi->zh, 4.27M)"),
        load_pairs(HF / "1688/descriptions/zh_to_vi/1688_description_pairs_zh_vi.parquet",
                   "H1_1688_desc (zh->vi)", "zh->vi"),
        load_pairs(HF / "tiki/descriptions/vi_to_zh/tiki_description_pairs_vi_zh.parquet",
                   "H2_tiki_desc (vi->zh)", "vi->zh"),
        load_pairs(HF / "tiki/descriptions/vi_to_zh_context/tiki_description_pairs_context_vi_zh.parquet",
                   "H3_tiki_desc_ctx (vi->zh)", "vi->zh"),
    ]

    tok = None
    if args.tokenize:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M",
                                            src_lang="vie_Latn", tgt_lang="zho_Hans")

    ev = pd.read_parquet(ROOT / "data/cleaned/eval_F_v2.parquet")
    ev_products = set(ev.product_id.astype(str))
    res = {}
    for df in sets:
        m = metrics(df, tok)
        m["eval_product_overlap"] = len(set(df.product_id) & ev_products)
        res[df.dataset.iloc[0]] = m

    # overlap giữa các bộ (product_id)
    names = list(res)
    overlap = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa = set(sets[i].product_id); pb = set(sets[names.index(b)].product_id)
            overlap[f"{a} ∩ {b}"] = len(pa & pb)
    res["_overlap_products"] = overlap
    res["_eval_products"] = len(ev_products)

    # leak check: sản phẩm eval nằm ở split nào của units gốc
    leak = {}
    for name, path in [("A_all", "data/cleaned/processed_A/units.parquet"),
                       ("B_all", "data/cleaned/processed_B/units.parquet")]:
        u = pd.read_parquet(ROOT / path)
        u["product_id"] = u.product_id.astype(str)
        hit = u[u.product_id.isin(ev_products)]
        leak[name] = {"rows_hit": int(len(hit)), "splits": hit.split.value_counts().to_dict(),
                      "in_train": int((hit.split == "train").sum())}
    res["_leak_check"] = leak

    (ROOT / "reports/dataset_comparison.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    def f(v):
        return f"{v:,.0f}".replace(",", ".")

    md = ["# So sánh bộ dữ liệu — unified", "",
          f"Eval tham chiếu: `eval_F_v2` ({len(ev)} dòng, {len(ev_products)} sản phẩm).", "",
          "| Bộ | Hướng | Dòng | Sản phẩm | Domain | Token (src/tgt) | Ký tự src (med/p95) | Ký tự tgt (med/p95) | Rỗng | Trùng source | CJK src/tgt | Việt src/tgt | Trùng product với eval |",
          "|---|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for name in names:
        m = res[name]
        tok_txt = (f"{f(m.get('src_tokens', 0))}/{f(m.get('tgt_tokens', 0))}"
                   if "src_tokens" in m else "—")
        md.append(f"| {name} | {m['direction']} | {f(m['rows'])} | {f(m['products'])} | "
                  f"{', '.join(f'{k}:{v}' for k, v in list(m['domains'].items())[:3])} | {tok_txt} | "
                  f"{m['src_med']:.0f}/{m['src_p95']:.0f} | {m['tgt_med']:.0f}/{m['tgt_p95']:.0f} | "
                  f"{m['empty']} | {m['dup_source']} | {m['cjk_src']:.2f}/{m['cjk_tgt']:.2f} | "
                  f"{m['vi_src']:.2f}/{m['vi_tgt']:.2f} | {m['eval_product_overlap']} |")

    md += ["", "## Trùng lặp product_id giữa các bộ", ""]
    for k, v in overlap.items():
        md.append(f"- {k}: **{v}** sản phẩm")
    md += ["", "## Leak check (eval_F_v2 product_id trong units gốc)", ""]
    for k, v in leak.items():
        md.append(f"- {k}: {v['rows_hit']} dòng khớp, split = {v['splits']}, **trong train = {v['in_train']}**")
    md += ["", "→ Eval products chỉ nằm ở **test split**; train phải lọc `split == 'train'` (đã áp dụng cho A_train/B_train_sub).", ""]
    md += ["", "## Đọc kết quả", "",
           "- H1/H2/H3 là **cặp thuộc tính** (name:value), không phải câu; độ dài ngắn, nhiều boilerplate.",
           "- A gồm title + attribute; B-subsample gồm title + description (câu dài) — không so trực tiếp độ dài.",
           "- Trùng `product_id` với eval = 0 là điều kiện leak-check; nếu >0 phải loại trước khi train.",
           "- H1 là zh→vi (ngược chiều với A/B); chỉ dùng làm dữ liệu bổ trợ/đánh giá chéo, không trộn trực tiếp."]
    (ROOT / "reports/DATASET_COMPARISON_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:10]))
    print("\nwrote reports/DATASET_COMPARISON_REPORT.md")


if __name__ == "__main__":
    main()
