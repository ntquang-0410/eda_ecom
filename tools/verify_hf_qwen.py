#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify backup Qwen trên HF trước khi shutdown."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = os.environ.get("QWEN_HF_REPO", "ntquang0410/qwen4b-tiki-campaign-1792")
RUNS = [
    ("qwen4b_a_s42", "natural", 42, "qwen4b_a_1792"),
    ("qwen4b_a_s123", "natural", 123, "qwen4b_a_1792"),
    ("qwen4b_a_s2024", "natural", 2024, "qwen4b_a_1792"),
    ("qwen4b_b_s42", "balanced", 42, "qwen4b_b_1792"),
    ("qwen4b_b_s123", "balanced", 123, "qwen4b_b_1792"),
    ("qwen4b_b_s2024", "balanced", 2024, "qwen4b_b_1792"),
    ("qwen4b_h2h3_ablation_s42", "natural", 42, "qwen4b_h2h3_ablation"),
]


def expected() -> list[str]:
    out = []
    for run, cfg, seed, cell in RUNS:
        out += [f"{run}/final/adapter_model.safetensors", f"{run}/final/adapter_config.json"]
        out += [f"{run}/step{st}/adapter_model.safetensors" for st in (100, 200, 300, 400)]
        out += [f"hyps/{run}/hyp_{cfg}_seed{seed}.parquet",
                f"hyps/{run}/run_manifest_{cfg}_seed{seed}.json"]
        out += [f"scores/{cell}/seed{seed}.parquet", f"scores/{cell}/seed{seed}.manifest.json"]
    out += ["MASTER_REPORT.md", "reports/MASTER_REPORT.md",
            "QWEN_CAMPAIGN_SCORES.md", "reports/QWEN_CAMPAIGN_SCORES.md",
            "QWEN_VS_NLLB.md", "reports/QWEN_VS_NLLB.md"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--ab-only", action="store_true")
    args = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    tree = list(api.list_repo_tree(REPO, repo_type="model", recursive=True))
    sizes = {getattr(x, "path", ""): getattr(x, "size", 0) for x in tree if getattr(x, "path", "")}
    exp = expected()
    if args.ab_only:
        exp = [p for p in exp if not p.startswith("qwen4b_h2h3_ablation_s42/")
               and not p.startswith("scores/qwen4b_h2h3_ablation/")]
    missing = [p for p in exp if p not in sizes or sizes[p] <= 0]
    if args.json:
        print(json.dumps({"repo": REPO, "ok": not missing, "missing": missing}, ensure_ascii=False, indent=2))
    else:
        for p in exp:
            print(("OK  " if p in sizes and sizes[p] > 0 else "MISS"), p)
        print(f"\n{len(exp)-len(missing)}/{len(exp)} OK; missing={len(missing)}")
    raise SystemExit(0 if not missing else 1)


if __name__ == "__main__":
    main()
