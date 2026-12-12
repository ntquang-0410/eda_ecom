#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference + chấm COMET-da cho model zh->vi (Qwen3-4B + LoRA adapter).

Chạy trên A100:
  python3 tools/eval_zh_vi_campaign.py \
    --ckpt /content/zhvi/runs/qwen4b_zhvi_s42/adapter_natural_seed42 \
    --model /content/zhvi/Qwen3-4B \
    --out-dir /content/zhvi/runs/zhvi_eval

Hai tập eval:
  1. eval_1688_zh_vi.parquet       — reference người (231 dòng)
  2. eval_1688_super_vi.parquet    — reference Qwen3.8-27B (231 dòng, cột target)

Kết quả: hyp_*.parquet, comet_*.parquet, score_report.json, SCORE_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eval_frame(path: Path, ref_col: str) -> pd.DataFrame:
    d = pd.read_parquet(path).copy()
    d["eval_id"] = d.eval_id.astype(str)
    ref = d[ref_col] if ref_col in d.columns else d["reference"]
    d["reference"] = ref.fillna("").astype(str)
    d["source"] = d.source.fillna("").astype(str)
    if "max_new" not in d.columns:
        d["max_new"] = 256
    d["max_new"] = d.max_new.fillna(256).astype(int)
    keep = ["eval_id", "dataset", "pair_type", "source", "reference", "max_new"]
    return d[keep].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="thư mục adapter LoRA (local) hoặc repo_id/subfolder trên HF")
    ap.add_argument("--model", default="/content/zhvi/Qwen3-4B")
    ap.add_argument("--out-dir", default=str(ROOT / "runs/zhvi_eval"))
    ap.add_argument("--eval-standard", default=str(ROOT / "data/cleaned/eval_1688_zh_vi.parquet"))
    ap.add_argument("--eval-super", default=str(ROOT / "data/cleaned/eval_1688_super_vi.parquet"))
    ap.add_argument("--eval-max-seq", type=int, default=1536)
    ap.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tpu_weight_train import generate_rows

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = args.ckpt
    if not Path(ckpt).exists():
        # ckpt dạng HF: repo_id/path_in_repo
        from huggingface_hub import snapshot_download
        repo, _, sub = ckpt.partition("/")
        log(f"tải adapter từ HF {repo} :: {sub or '.'}")
        ckpt = snapshot_download(repo, repo_type="model",
                                 allow_patterns=[f"{sub}/**" if sub else "**"],
                                 token=os.environ.get("HF_TOKEN"))
        if sub:
            ckpt = str(Path(ckpt) / sub)

    log(f"load model {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=Path(args.model).exists(), low_cpu_mem_usage=True).to("cuda").eval()
    model = PeftModel.from_pretrained(base, ckpt).eval()
    model.config.use_cache = True
    log(f"adapter {ckpt}")

    sets = [
        ("standard", eval_frame(Path(args.eval_standard), "reference")),
        ("super", eval_frame(Path(args.eval_super), "target")),
    ]
    hyps: dict[str, pd.DataFrame] = {}
    for name, frame in sets:
        log(f"infer {name}: {len(frame)} dòng")
        recs = generate_rows(model, tok, frame, 0, 1, "cuda", args.eval_max_seq, truncate=True)
        mp = {str(r["eval_id"]): str(r.get("hypothesis", "")).strip() for r in recs}
        h = frame.copy()
        h["hypothesis"] = [mp.get(e, "") for e in h.eval_id]
        h["config"] = "natural"
        h["seed"] = 42
        hp = out / f"hyp_{name}.parquet"
        h.to_parquet(hp, index=False)
        hyps[name] = h
        log(f"{name}: empty={int(h.hypothesis.str.strip().eq('').sum())}/{len(h)} -> {hp}")

    del model, base
    torch.cuda.empty_cache()

    log("load COMET-da")
    from comet import download_model, load_from_checkpoint
    ckpt_path = download_model(args.comet_model)
    comet = load_from_checkpoint(ckpt_path)

    summary: dict[str, dict] = {}
    rows_all = []
    for name, h in hyps.items():
        data = [{"src": s, "mt": m, "ref": r}
                for s, m, r in zip(h.source, h.hypothesis, h.reference)]
        res = comet.predict(data, batch_size=16, gpus=1, progress_bar=False)
        per = h[["eval_id", "dataset", "pair_type"]].copy()
        per["hyp"] = h.hypothesis.to_numpy()
        per["ref"] = h.reference.to_numpy()
        per["comet_da"] = [float(x) for x in res.scores]
        per["set"] = name
        per.to_parquet(out / f"comet_{name}.parquet", index=False)
        rows_all.append(per)
        by_type = per.groupby("pair_type").comet_da.mean().round(4).to_dict()
        summary[name] = {
            "rows": int(len(per)),
            "comet_da": round(float(res.system_score), 4),
            "empty_hyp": int(h.hypothesis.str.strip().eq("").sum()),
            "by_pair_type": {str(k): float(v) for k, v in by_type.items()},
        }
        log(f"COMET-da {name}: {summary[name]['comet_da']} ({len(per)} dòng)")

    (out / "score_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Eval zh→vi — Qwen3-4B LoRA (seed 42)", "",
          "| Tập | Dòng | COMET-da | Empty |", "|---|---:|---:|---:|"]
    for name, s in summary.items():
        md.append(f"| {name} | {s['rows']} | **{s['comet_da']:.4f}** | {s['empty_hyp']} |")
    md += ["", "## COMET-da theo pair_type", ""]
    for name, s in summary.items():
        md.append(f"- **{name}**: " + ", ".join(f"{k}={v:.4f}" for k, v in s["by_pair_type"].items()))
    md += ["", "Model chấm: `Unbabel/wmt22-comet-da`. Inference greedy, max_seq=1536.", ""]
    (out / "SCORE_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
