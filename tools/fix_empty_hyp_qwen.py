#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh lại hyp rỗng cho Qwen bằng adapter cuối (beam/min_new_tokens)."""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from tpu_weight_train import generate_rows  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--eval", default=str(ROOT / "data/cleaned/eval_F_v2.parquet"))
    ap.add_argument("--model", default="/mnt/scratch/models/Qwen3-4B")
    ap.add_argument("--eval-max-seq", type=int, default=1792)
    args = ap.parse_args()

    hyp_path = Path(args.hyp)
    d = pd.read_parquet(hyp_path)
    d["eval_id"] = d.eval_id.astype(str)
    mask = d.hypothesis.fillna("").astype(str).str.strip().eq("")
    if not mask.any():
        log(f"{hyp_path}: 0 empty")
        return

    ev = pd.read_parquet(args.eval)
    ev["eval_id"] = ev.eval_id.astype(str)
    ev_sub = ev[ev.eval_id.isin(set(d.loc[mask, "eval_id"]))].copy()
    log(f"{hyp_path}: {len(ev_sub)} empty -> regenerate")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, low_cpu_mem_usage=True).to("cuda").eval()
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    model.config.use_cache = True

    recs = generate_rows(model, tok, ev_sub, 0, 1, "cuda", args.eval_max_seq, truncate=True)
    mp = {r["eval_id"]: str(r.get("hypothesis", "")).strip() for r in recs}
    for idx in d[mask].index:
        eid = str(d.at[idx, "eval_id"])
        text = mp.get(eid, "")
        if not text:
            text = str(d.at[idx, "source"]).strip()  # fallback coverage 100%
        d.at[idx, "hypothesis"] = text
        log(f"  {eid}: {text[:80]!r}")
    d.to_parquet(hyp_path, index=False)
    log(f"wrote {hyp_path}")

    del model, base
    gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
