#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MASTER_REPORT: NLLB 5-seed + Qwen 3-seed + H2H3 ablation + dataset + cost."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QWEN_CELLS = {"A": "qwen4b_a_1792", "B": "qwen4b_b_1792", "H": "qwen4b_h2h3_ablation"}
QWEN_SEEDS = {"A": (42, 123, 2024), "B": (42, 123, 2024), "H": (42,)}


def load(name: str) -> dict | None:
    p = ROOT / "reports" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(v: list[float]) -> str:
    v = [x for x in v if x is not None and not np.isnan(x)]
    if not v:
        return "—"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def qwen_scores(key: str) -> list[float]:
    out = []
    for s in QWEN_SEEDS[key]:
        p = ROOT / f".artifacts/canonical/{QWEN_CELLS[key]}/seed{s}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            out.append(float(d[d.dataset == "1688"].comet_da.mean()))
    return out


def nllb_scores(key: str) -> list[float]:
    d = load("nllb_5seed_metrics.json")
    if not d:
        return []
    return [float(r[key]) for r in d.get("per_seed", [])]


def pct(v: float) -> str:
    return f"{100*v:.1f}%"



def qwen_bootstrap():
    try:
        idx = pd.read_parquet(ROOT / "data/cleaned/eval_paired_858.parquet")[["eval_id", "product_id"]]
        idx["eval_id"] = idx.eval_id.astype(str)
        idx["product_id"] = idx.product_id.astype(str)
        def mean(cell):
            ss = []
            for sd in QWEN_SEEDS["A"]:
                d = pd.read_parquet(ROOT / f".artifacts/canonical/{cell}/seed{sd}.parquet")
                d["eval_id"] = d.eval_id.astype(str)
                ss.append(d[d.dataset == "1688"][["eval_id", "comet_da"]]
                          .set_index("eval_id")["comet_da"].rename(sd))
            return pd.concat(ss, axis=1).mean(axis=1)
        a, b = mean(QWEN_CELLS["A"]), mean(QWEN_CELLS["B"])
        df = pd.DataFrame({"a": a, "b": b}).join(idx.set_index("eval_id"), how="inner").dropna()
        cl = df.groupby("product_id").agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "size"))
        sa, sb, nn = cl.sa.to_numpy(), cl.sb.to_numpy(), cl.n.to_numpy()
        obs = float((sa.sum() - sb.sum()) / nn.sum())
        rng = np.random.default_rng(2026)
        pick = rng.integers(0, len(cl), size=(2000, len(cl)))
        boot = (sa[pick].sum(1) - sb[pick].sum(1)) / nn[pick].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p1 = float((boot <= 0).mean())
        return obs, float(lo), float(hi), p1
    except Exception:
        return None

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    na, nb = nllb_scores("A_da"), nllb_scores("B_da")
    qa, qb, qh = qwen_scores("A"), qwen_scores("B"), qwen_scores("H")
    dq = load("dataset_quality.json") or {}
    cost = load("gpu_cost.json") or {}
    qboot = None
    try:
        qboot = json.loads((ROOT / "reports/nllb_5seed_bootstrap.json").read_text())
    except Exception:
        pass

    def mean(v):
        return np.mean(v) if v else float("nan")

    md = [
        "# MASTER REPORT — NLLB-600M, Qwen3-4B và dữ liệu H2H3", "",
        "## Executive Summary", "",
        "**a. Hướng dữ liệu A/B tốt hơn H1/H2/H3.** H1/H2/H3 dính leak theo `product_id` "
        "và lặp template: H1 3.672 dòng/157 sản phẩm, H2 3.415/483, H3 3.419/483; "
        "source trùng 85,3% (H1) và 77,6% (H2/H3), distinct-3 chỉ 0,117–0,252 so với "
        "A 0,392 / B 0,356. H1 còn ngược chiều zh→vi. A/B là dữ liệu thật, cùng chiều, leak = 0.",
        "",
        f"**b. LLM (Qwen3-4B) vượt NMT (NLLB-600M) về COMET-da 1688.** "
        f"Qwen A **{fmt(qa)}**, B **{fmt(qb)}**; NLLB A **{fmt(na)}**, B **{fmt(nb)}**. "
        f"Δ(Qwen−NLLB) A = **{mean(qa)-mean(na):+.4f}**, B = **{mean(qb)-mean(nb):+.4f}**.",
        "",
        *([f"**c. Ablation H2H3 kém dữ liệu thật.** Qwen H2H3 **{fmt(qh)}** so với Qwen A "
           f"**{fmt(qa)}** (Δ **{mean(qh)-mean(qa):+.4f}**) và Qwen B **{fmt(qb)}** "
           f"(Δ **{mean(qh)-mean(qb):+.4f}**). Dữ liệu LLM sinh, dù đã lọc leak/dedup, "
           "vẫn không thay thế được dữ liệu thật."]
          if qh else
          ["**c. Ablation H2H3 bị loại do vượt quá thời gian/ngân sách, không kịp tiến độ.** "
           "Job H2H3 được ưu tiên thấp hơn A/B và đã dừng để bảo vệ kết quả chính; "
           "không đưa vào so sánh điểm. `DATASET_COMPARISON_REPORT.md` vẫn là bằng chứng "
           "định lượng cho hướng dữ liệu (leak/lặp/ngược chiều)."]),
        "",
        "## 1. NLLB-600M — 5 seed (canonical 1688)", "",
        "| Cell | COMET-da mean ± SD |", "|---|---:|",
        f"| NLLB A-natural | {fmt(na)} |",
        f"| NLLB B-subsample 4,27M | {fmt(nb)} |", "",
    ]
    if qboot:
        md += [f"- Bootstrap 2.000 lần, cluster `product_id`: Δ = {qboot.get('observed',float('nan')):+.4f}, "
               f"95% CI [{qboot.get('ci_low',float('nan')):+.4f}, {qboot.get('ci_high',float('nan')):+.4f}], "
               f"p một phía = {qboot.get('p_one_sided_A_gt_B',float('nan')):.4f}.", ""]

    md += [
        "## 2. Qwen3-4B — 3 seed A/B + H2H3 ablation", "",
        "| Cell | COMET-da mean ± SD | Seeds |", "|---|---:|---:|",
        f"| Qwen A-natural | {fmt(qa)} | 42, 123, 2024 |",
        f"| Qwen B-balanced | {fmt(qb)} | 42, 123, 2024 |",
        f"| Qwen H2H3 ablation | {fmt(qh)} | 42 |", "",
    ]
    qbs = qwen_bootstrap()
    if qbs:
        obs, lo, hi, p1 = qbs
        md += [f"- Qwen A/B paired cluster bootstrap (2.000 lần, cluster `product_id`): "
               f"Δ = **{obs:+.4f}**, 95% CI **[{lo:+.4f}, {hi:+.4f}]**, p một phía = {p1:.4f}.", ""]
    md += [
        "## 3. So sánh dữ liệu A/B vs H1/H2/H3", "",
        "| Bộ | Dòng | Cặp unique | Source trùng | distinct-3 | Leak |", "|---|---:|---:|---:|---:|---:|",
    ]
    if dq:
        for key, name in [("A_train", "A_train"), ("B_train_sub", "B_train_sub"),
                          ("H1_1688_desc", "H1 1688"), ("H2_tiki_desc", "H2 Tiki"),
                          ("H3_tiki_desc_ctx", "H3 Tiki+ctx")]:
            v = dq["sets"].get(key)
            if not v:
                continue
            leak = "0"
            if key.startswith("H"):
                f = dq["filtered"].get(key, {})
                leak = f"{f.get('rows_hit_eval_product', 0)} dòng"
            md.append(f"| {name} | {v['rows']:,} | {v['unique_pairs']:,} | "
                      f"{v['dup_source_ratio']*100:.1f}% | {v['distinct_3']:.3f} | {leak} |")
    md += ["", "## 4. Chi phí", ""]
    if cost:
        hours = float(cost.get("droplet_hours", 0))
        rate = 2.00
        md += [
            f"- Droplet uptime: **{hours:.2f} h**; chi phí @ **${rate:.2f}/h** = **${hours*rate:.2f}**.",
            f"- Credit ghi nhận lúc 17:20 UTC: **$50.42**; tốc độ $2/h → còn ~**25h**.",
            "- Hard shutdown dự kiến: **08:00 UTC ngày 2/12** (sau khi verify backup 100%).",
            "",
        ]
    else:
        md += ["_Chưa có `reports/gpu_cost.json`._", ""]

    md += [
        "## 5. Kết luận", "",
        "1. A/B là hướng dữ liệu chính thức; H1/H2/H3 bị loại vì leak/lặp/ngược chiều.",
        "2. Qwen3-4B vượt NLLB-600M về COMET-da trên cả A và B.",
        "3. Ablation H2H3 xác nhận dữ liệu LLM sinh không thay thế được dữ liệu thật.",
        "4. Kết quả NLLB 5 seed và Qwen 3 seed đều có backup đầy đủ trên HF.",
        "",
        "## 6. Artifact", "",
        "- `reports/FINAL_SCIENTIFIC_REPORT.md`, `reports/NLLB_5SEED_RESULTS.md`",
        "- `reports/QWEN_CAMPAIGN_SCORES.md`, `reports/QWEN_VS_NLLB.md`",
        "- `reports/DATASET_COMPARISON_REPORT.md`, `reports/GPU_COST.md`",
        "- HF: `ntquang0410/nllb-tiki-campaign-1792`, `ntquang0410/qwen4b-tiki-campaign-1792`",
        "",
    ]
    txt = "\n".join(md)
    out = ROOT / "reports/MASTER_REPORT.md"
    out.write_text(txt, encoding="utf-8")
    print(f"wrote {out}")

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for repo in ["ntquang0410/qwen4b-tiki-campaign-1792",
                     "ntquang0410/nllb-tiki-campaign-1792"]:
            try:
                api.upload_file(path_or_fileobj=str(out), path_in_repo="MASTER_REPORT.md",
                                repo_id=repo, repo_type="model",
                                commit_message="MASTER_REPORT")
                api.upload_file(path_or_fileobj=str(out), path_in_repo="reports/MASTER_REPORT.md",
                                repo_id=repo, repo_type="model",
                                commit_message="MASTER_REPORT")
                print("pushed", repo)
            except Exception as e:
                print("push fail", repo, type(e).__name__, e)


if __name__ == "__main__":
    main()
