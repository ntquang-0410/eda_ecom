#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference Qwen từ một checkpoint adapter (dùng cho hard deadline).

  python3 tools/infer_qwen_from_ckpt.py \
    --ckpt runs/qwen4b_a_s42/adapter_natural_seed42_ckpt \
    --hyp runs/qwen4b_a_s42/hyp_natural_seed42.parquet \
    --config natural --seed 42
"""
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--config", default="natural")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="/mnt/scratch/models/Qwen3-4B")
    ap.add_argument("--eval", default=str(ROOT / "data/cleaned/eval_F_v2.parquet"))
    ap.add_argument("--eval-max-seq", type=int, default=1792)
    args = ap.parse_args()

    ev = pd.read_parquet(args.eval)
    ev["eval_id"] = ev.eval_id.astype(str)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, low_cpu_mem_usage=True).to("cuda").eval()
    model = PeftModel.from_pretrained(base, args.ckpt).eval()
    model.config.use_cache = True
    log(f"infer {args.ckpt} -> {args.hyp} ({len(ev)} rows)")
    recs = generate_rows(model, tok, ev, 0, 1, "cuda", args.eval_max_seq, truncate=True)
    hyp = ev[["eval_id", "dataset", "pair_type", "source", "reference"]].copy()
    mp = {r["eval_id"]: str(r.get("hypothesis", "")).strip() for r in recs}
    hyp["hypothesis"] = [mp.get(e, "") for e in hyp.eval_id]
    hyp["config"] = args.config
    hyp["seed"] = args.seed
    Path(args.hyp).parent.mkdir(parents=True, exist_ok=True)
    hyp.to_parquet(args.hyp, index=False)
    log(f"wrote {args.hyp}: rows={len(hyp)} empty={int(hyp.hypothesis.str.strip().eq('').sum())}")
    del model, base
    gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
