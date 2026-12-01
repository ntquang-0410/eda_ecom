#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Push lại toàn bộ A/B (adapter final, hyp, manifest, scores, reports) lên HF."""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REPO = "ntquang0410/qwen4b-tiki-campaign-1792"
RUNS = [
    ("qwen4b_a_s42", "natural", 42, "qwen4b_a_1792"),
    ("qwen4b_a_s123", "natural", 123, "qwen4b_a_1792"),
    ("qwen4b_a_s2024", "natural", 2024, "qwen4b_a_1792"),
    ("qwen4b_b_s42", "balanced", 42, "qwen4b_b_1792"),
    ("qwen4b_b_s123", "balanced", 123, "qwen4b_b_1792"),
    ("qwen4b_b_s2024", "balanced", 2024, "qwen4b_b_1792"),
]


def main() -> None:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    for run, cfg, seed, cell in RUNS:
        ad = ROOT / f"runs/{run}/adapter_{cfg}_seed{seed}"
        if ad.exists():
            api.upload_folder(folder_path=str(ad), path_in_repo=f"{run}/final",
                              repo_id=REPO, repo_type="model",
                              commit_message=f"final {run}", ignore_patterns=["README.md"])
        for f in [f"runs/{run}/hyp_{cfg}_seed{seed}.parquet",
                  f"runs/{run}/run_{cfg}_seed{seed}.json",
                  f"runs/{run}/run_manifest_{cfg}_seed{seed}.json"]:
            p = ROOT / f
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f"hyps/{run}/{p.name}",
                                repo_id=REPO, repo_type="model", commit_message=f"backup {run}")
    for cell in ("qwen4b_a_1792", "qwen4b_b_1792"):
        folder = ROOT / f".artifacts/canonical/{cell}"
        if folder.exists():
            api.upload_folder(folder_path=str(folder), path_in_repo=f"scores/{cell}",
                              repo_id=REPO, repo_type="model", commit_message=f"scores {cell}")
    for f in ["reports/QWEN_CAMPAIGN_SCORES.md", "reports/QWEN_VS_NLLB.md",
              "reports/MASTER_REPORT.md"]:
        p = ROOT / f
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"reports/{p.name}",
                            repo_id=REPO, repo_type="model", commit_message="report")
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name,
                            repo_id=REPO, repo_type="model", commit_message="report")
    print("push A/B done")


if __name__ == "__main__":
    main()
