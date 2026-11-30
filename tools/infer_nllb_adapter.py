#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference dự phòng cho một adapter NLLB (dùng khi trainer chết ở bước eval).

Sinh file hyp cùng schema với `tools/train_nllb.py` để `tools/score_canonical.py`
dùng lại được.

Chạy:
  python3 tools/infer_nllb_adapter.py --eval data/cleaned/eval_F_v2.parquet \
      --adapter runs/nllb_a_s7/adapter_final --out runs/nllb_a_s7/hyp_seed7.parquet \
      --seed 7 --eval-max-seq 1792 --config-label nllb_a
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-max-seq", type=int, default=1792)
    ap.add_argument("--config-label", default="nllb")
    ap.add_argument("--max-new", type=int, default=0, help="cap max_new_tokens (0 = theo eval)")
    args = ap.parse_args()

    ev = pd.read_parquet(args.eval)
    tok = AutoTokenizer.from_pretrained(args.base_model, src_lang="vie_Latn", tgt_lang="zho_Hans")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tgt_id = tok.convert_tokens_to_ids("zho_Hans")

    base = AutoModelForSeq2SeqLM.from_pretrained(args.base_model, dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.to("cuda").eval()
    model.config.use_cache = True
    log(f"loaded {args.adapter} | eval {len(ev)} | max_seq {args.eval_max_seq}")

    recs = []
    for max_new, part in ev.groupby("max_new"):
        part = part.reset_index(drop=True)
        mn = int(max_new) if not args.max_new else min(int(max_new), args.max_new)
        bs = 1 if mn > 300 else 8
        log(f"infer max_new={max_new} rows={len(part)} bs={bs}")
        for k in range(0, len(part), bs):
            chunk = part.iloc[k:k + bs]
            enc = tok([str(x) for x in chunk.source], return_tensors="pt", padding=True,
                      truncation=True, max_length=args.eval_max_seq,
                      add_special_tokens=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**enc, forced_bos_token_id=tgt_id, max_new_tokens=mn,
                                     do_sample=False, num_beams=1, eos_token_id=tok.eos_token_id,
                                     pad_token_id=tok.pad_token_id)
            for eid, text in zip(chunk.eval_id, tok.batch_decode(gen, skip_special_tokens=True)):
                recs.append({"eval_id": eid, "hypothesis": text.strip()})

    hyp = ev[["eval_id", "dataset", "pair_type", "source", "reference"]].copy()
    h = pd.DataFrame(recs).set_index("eval_id")
    hyp["hypothesis"] = [str(h.hypothesis.get(e, "")) for e in hyp.eval_id]
    hyp["config"] = args.config_label
    hyp["seed"] = args.seed
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hyp.to_parquet(dst, index=False)
    log(f"WROTE {dst} rows={len(hyp)} empty={int(hyp.hypothesis.str.strip().eq('').sum())}")


if __name__ == "__main__":
    main()
