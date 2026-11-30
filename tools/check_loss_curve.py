#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Đo loss train/dev trên từng checkpoint đã lưu (sau khi train xong).

Vì trainer bản đang chạy không log loss từng bước, script này dựng lại
đường cong loss từ các checkpoint 100/200/300/400/final:
  - train: batch cố định 64 dòng lấy từ tập train của run
  - dev:   batch cố định 64 dòng lấy từ split dev (không dính eval/test)

Chạy khi GPU đã trống:
  python3 tools/check_loss_curve.py --steps 100,200,300,400,final
Xuất: reports/loss_curve.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"nllb_a_s{s}" for s in (7, 42, 123, 2024, 2025)] + \
       [f"nllb_b_s{s}" for s in (7, 42, 123, 2024, 2025)]
UNITS = {
    "a": {"train": ROOT / "data/cleaned/nllb_a_train.parquet",
          "dev": ROOT / "data/cleaned/processed_A/units.parquet"},
    "b": {"train": ROOT / "data/cleaned/nllb_b_subsample_train_4.27M.parquet",
          "dev": ROOT / "data/cleaned/processed_B/units.parquet"},
}


def collate(items, tok):
    mi = max(len(x[0]) for x in items)
    mo = max(len(x[1]) for x in items)
    inp, att, lab = [], [], []
    for a, b in items:
        inp.append(a + [tok.pad_token_id] * (mi - len(a)))
        att.append([1] * len(a) + [0] * (mi - len(a)))
        lab.append(b + [-100] * (mo - len(b)))
    return {"input_ids": torch.tensor(inp).cuda(),
            "attention_mask": torch.tensor(att).cuda(),
            "labels": torch.tensor(lab).cuda()}


def make_batch(tok, path: Path, n: int, max_seq: int, split: str | None):
    u = pd.read_parquet(path)
    if split:
        u = u[u.split == split].reset_index(drop=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(u), size=min(n, len(u)), replace=False)
    items = []
    for i in idx:
        a = tok(str(u.source_text.iloc[i]).strip(), add_special_tokens=True,
                truncation=True, max_length=max_seq)["input_ids"]
        b = tok(str(u.target_text.iloc[i]).strip(), add_special_tokens=True,
                truncation=True, max_length=max_seq)["input_ids"]
        if len(a) >= 2 and len(b) >= 2:
            items.append((a, b))
    return collate(items, tok)


def adapter_path(run: str, step: str, repo: str) -> Path | None:
    if step == "final":
        p = ROOT / "runs" / run / "adapter_final"
        return p if p.exists() else None
    ckpt = ROOT / "runs" / run / "adapter_ckpt"
    step_file = ckpt / "STEP.txt"
    if step_file.exists() and step_file.read_text().strip() == str(step):
        return ckpt
    from huggingface_hub import hf_hub_download
    local = ROOT / "runs" / "_hf" / run / f"step{step}"
    try:
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            hf_hub_download(repo_id=repo, filename=f"{run}/step{step}/{f}",
                            repo_type="model", local_dir=str(local))
        return local / run / f"step{step}"
    except Exception as e:
        print(f"  ! không tải được {run} step {step}: {type(e).__name__}: {e}", flush=True)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="final")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=1792)
    ap.add_argument("--repo", default=os.environ.get("HF_REPO_ID", "ntquang0410/nllb-tiki-campaign-1792"))
    ap.add_argument("--base-model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--runs", default=",".join(RUNS))
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]

    tok = AutoTokenizer.from_pretrained(args.base_model, src_lang="vie_Latn", tgt_lang="zho_Hans")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    batches = {k: {"train": make_batch(tok, v["train"], args.n, args.max_seq, None),
                   "dev": make_batch(tok, v["dev"], args.n, args.max_seq, "dev")}
               for k, v in UNITS.items()}
    for k, v in batches.items():
        print(f"batch {k}: train {v['train']['input_ids'].shape[0]} | "
              f"dev {v['dev']['input_ids'].shape[0]}", flush=True)

    out = {}
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        key = "a" if "_a_" in run else "b"
        out[run] = {}
        for step in steps:
            path = adapter_path(run, step, args.repo)
            if path is None:
                continue
            try:
                base = AutoModelForSeq2SeqLM.from_pretrained(
                    args.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
                model = PeftModel.from_pretrained(base, str(path)).eval()
                rec = {}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for split, batch in batches[key].items():
                        rec[split] = round(float(model(**batch).loss), 5)
                out[run][step] = rec
                print(f"{run} step {step}: train {rec['train']:.4f} | dev {rec['dev']:.4f}", flush=True)
                del model, base
            except Exception as e:
                print(f"{run} step {step} FAIL {type(e).__name__}: {e}", flush=True)
            gc.collect(); torch.cuda.empty_cache()

    (ROOT / "reports/loss_curve.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote reports/loss_curve.json")


if __name__ == "__main__":
    main()
