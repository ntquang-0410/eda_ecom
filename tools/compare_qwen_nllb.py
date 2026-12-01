#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""So sánh Qwen3-4B (3 seed) với NLLB-600M (5 seed) trên canonical 1688."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("HF_REPO_ID", "ntquang0410/qwen4b-tiki-campaign-1792")


def qwen_vals(cell: str, seeds=(42, 123, 2024)) -> list[float]:
    out = []
    for s in seeds:
        p = ROOT / f".artifacts/canonical/{cell}/seed{s}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            out.append(float(d[d.dataset == "1688"].comet_da.mean()))
    return out


def nllb_vals(key: str) -> list[float]:
    p = ROOT / "reports/nllb_5seed_metrics.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    return [float(r[key]) for r in d.get("per_seed", [])]


def fmt(v: list[float]) -> str:
    if not v:
        return "—"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    qa = qwen_vals("qwen4b_a_1792")
    qb = qwen_vals("qwen4b_b_1792")
    qh = qwen_vals("qwen4b_h2h3_ablation", seeds=(42,))
    na = nllb_vals("A_da")
    nb = nllb_vals("B_da")

    md = [
        "# Qwen3-4B vs NLLB-600M — canonical 1688", "",
        "| Model | Hướng A | Hướng B | Ablation H2H3 | Seeds |", "|---|---:|---:|---:|---:|",
        f"| Qwen3-4B | {fmt(qa)} | {fmt(qb)} | {fmt(qh)} | 42, 123, 2024 (H: 42) |",
        f"| NLLB-600M | {fmt(na)} | {fmt(nb)} | — | 7, 42, 123, 2024, 2025 |", "",
    ]
    if qa and na:
        md += [
            f"- Δ(Qwen − NLLB) trên A: **{np.mean(qa) - np.mean(na):+.4f}**",
            f"- Δ(Qwen − NLLB) trên B: **{np.mean(qb) - np.mean(nb):+.4f}**", "",
        ]
    if qh and qa:
        md += [
            f"- Δ(H2H3 ablation − Qwen A): **{np.mean(qh) - np.mean(qa):+.4f}**",
            f"- Δ(H2H3 ablation − Qwen B): **{np.mean(qh) - np.mean(qb):+.4f}**", "",
        ]
    md += [
        "Lưu ý: Qwen A/B 3 seed (42/123/2024); ablation H2H3 chỉ 1 seed 42. "
        "NLLB đủ 5 seed. So sánh là tham khảo, không phải bootstrap paired vì khác số seed.", "",
    ]
    txt = "\n".join(md)
    (ROOT / "reports/QWEN_VS_NLLB.md").write_text(txt, encoding="utf-8")
    # append to QWEN_CAMPAIGN_SCORES.md if it exists
    p = ROOT / "reports/QWEN_CAMPAIGN_SCORES.md"
    if p.exists():
        p.write_text(p.read_text(encoding="utf-8").rstrip() + "\n\n" + txt, encoding="utf-8")
    print(txt)

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for f in ["reports/QWEN_VS_NLLB.md", "reports/QWEN_CAMPAIGN_SCORES.md"]:
            fp = ROOT / f
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"reports/{fp.name}",
                                repo_id=REPO, repo_type="model",
                                commit_message="Qwen vs NLLB comparison")
        print("pushed comparison")


if __name__ == "__main__":
    main()
