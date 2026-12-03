#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiểm tra backup trên Hugging Face sau khi campaign kết thúc.

Kiểm tra đủ cho 10 run:
  - <run>/final/adapter_model.safetensors  (adapter_final)
  - <run>/step{100,200,300,400}/adapter_model.safetensors
  - hyps/<run>/manifest.json + hyp_seed<seed>.parquet
  - scores/<cell>/seed<seed>.parquet + seed<seed>.manifest.json
  - reports/NLLB_5SEED_RESULTS.md, CANONICAL_EVAL_V2.md, figures

Chạy: python3 tools/verify_hf_backup.py [--json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("HF_REPO_ID", "ntquang0410/nllb-tiki-campaign-1792")
RUNS = [f"nllb_a_s{s}" for s in (7, 42, 123, 2024, 2025)] + \
       [f"nllb_b_s{s}" for s in (7, 42, 123, 2024, 2025)]
CELLS = {"nllb_a_": "nllb_a_1792", "nllb_b_": "nllb_b_sub427_1792"}


def expected(run: str) -> list[str]:
    seed = int(run.rsplit("_s", 1)[1])
    cell = CELLS["nllb_a_"] if run.startswith("nllb_a_") else CELLS["nllb_b_"]
    out = [f"{run}/final/adapter_model.safetensors",
           f"{run}/final/manifest_step500.json"]
    out += [f"{run}/step{st}/adapter_model.safetensors" for st in (100, 200, 300, 400)]
    out += [f"hyps/{run}/manifest.json", f"hyps/{run}/hyp_seed{seed}.parquet"]
    out += [f"scores/{cell}/seed{seed}.parquet",
            f"scores/{cell}/seed{seed}.manifest.json"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--final", action="store_true",
                    help="kiểm tra thêm báo cáo khoa học cuối cùng + chi phí GPU")
    args = ap.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    try:
        tree = list(api.list_repo_tree(REPO, repo_type="model", recursive=True))
    except Exception as e:
        raise SystemExit(f"không list được {REPO}: {type(e).__name__}: {e}")
    sizes = {getattr(x, "path", ""): getattr(x, "size", 0) for x in tree
             if getattr(x, "path", "")}

    rows, missing = [], []
    for run in RUNS:
        for path in expected(run):
            ok = path in sizes and sizes[path] > 0
            rows.append({"run": run, "path": path, "ok": ok, "size": sizes.get(path, 0)})
            if not ok:
                missing.append(path)

    reports = ["reports/NLLB_5SEED_RESULTS.md", "reports/CANONICAL_EVAL_V2.md",
               "reports/loss_curve.json",
               "reports/figures/nllb_comet_by_seed.png",
               "reports/figures/nllb_bootstrap_delta.png",
               "reports/figures/nllb_loss_curve.png",
               "reports/figures/nllb_loss_curve_by_seed.png",
               "reports/figures/nllb_delta_by_stratum.png"]
    if args.final:
        reports += ["reports/FINAL_SCIENTIFIC_REPORT.md", "reports/GPU_COST.md",
                    "reports/gpu_cost.json", "reports/logs_archive.tar.gz"]
    for path in reports:
        ok = path in sizes and sizes[path] > 0
        rows.append({"run": "reports", "path": path, "ok": ok, "size": sizes.get(path, 0)})
        if not ok:
            missing.append(path)

    if args.json:
        print(json.dumps({"repo": REPO, "ok": not missing, "missing": missing,
                          "rows": rows}, ensure_ascii=False, indent=2))
    else:
        print(f"repo: {REPO}")
        for r in rows:
            mark = "OK " if r["ok"] else "MISS"
            print(f"{mark} {r['path']} ({r['size']:,} B)" if r["ok"] else f"{mark} {r['path']}")
        print(f"\n{len(rows)-len(missing)}/{len(rows)} file OK; missing={len(missing)}")
    raise SystemExit(0 if not missing else 1)


if __name__ == "__main__":
    main()
