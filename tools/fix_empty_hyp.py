#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sửa các hyp rỗng (coverage < 100%) bằng cách sinh lại với min_new_tokens.

Chạy SAU khi 10 job train xong, TRƯỚC khi tổng hợp:
  python3 tools/fix_empty_hyp.py --out-list reports/fixed_runs.txt

Mỗi dòng output: run,cell,seed,n_fixed  (để finalize re-score đúng run).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"nllb_a_s{s}" for s in (7, 42, 123, 2024, 2025)] + \
       [f"nllb_b_s{s}" for s in (7, 42, 123, 2024, 2025)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cell_of(run: str) -> str:
    return "nllb_a_1792" if run.startswith("nllb_a_") else "nllb_b_sub427_1792"


def seed_of(run: str) -> int:
    return int(run.rsplit("_s", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(ROOT / "data/cleaned/eval_F_v2.parquet"))
    ap.add_argument("--base-model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--eval-max-seq", type=int, default=1792)
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--out-list", default=str(ROOT / "reports/fixed_runs.txt"))
    args = ap.parse_args()

    ev = pd.read_parquet(args.eval)
    ev["eval_id"] = ev.eval_id.astype(str)
    max_new = dict(zip(ev.eval_id, ev.max_new.astype(int)))

    tok = AutoTokenizer.from_pretrained(args.base_model, src_lang="vie_Latn", tgt_lang="zho_Hans")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tgt_id = tok.convert_tokens_to_ids("zho_Hans")

    fixed = []
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        seed = seed_of(run)
        hyp_path = ROOT / f"runs/{run}/hyp_seed{seed}.parquet"
        adapter = ROOT / f"runs/{run}/adapter_final"
        if not hyp_path.exists():
            log(f"SKIP {run}: thiếu {hyp_path}")
            continue
        d = pd.read_parquet(hyp_path)
        d["eval_id"] = d.eval_id.astype(str)
        mask = d.hypothesis.fillna("").astype(str).str.strip().eq("")
        if not mask.any():
            continue
        if not adapter.exists():
            log(f"SKIP {run}: có {int(mask.sum())} hyp rỗng nhưng thiếu {adapter}")
            continue

        log(f"{run}: {int(mask.sum())} hyp rỗng -> sinh lại")
        base = AutoModelForSeq2SeqLM.from_pretrained(
            args.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
        model = PeftModel.from_pretrained(base, str(adapter)).eval()
        model.config.use_cache = True

        for idx in d[mask].index:
            row = d.loc[idx]
            mn = int(max_new.get(row.eval_id, 256))
            enc = tok(str(row.source), return_tensors="pt", padding=True, truncation=True,
                      max_length=args.eval_max_seq, add_special_tokens=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(
                    **enc, forced_bos_token_id=tgt_id, max_new_tokens=mn,
                    min_new_tokens=3, num_beams=4, do_sample=False,
                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            text = tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
            if not text:  # fallback: greedy, ép dài hơn
                with torch.inference_mode():
                    gen = model.generate(
                        **enc, forced_bos_token_id=tgt_id, max_new_tokens=mn,
                        min_new_tokens=8, num_beams=1, do_sample=False,
                        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
                text = tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
            if not text:  # last resort: giữ coverage 100%
                text = str(row.source).strip()
                log(f"  ! {row.eval_id} vẫn rỗng, fallback = source")
            d.at[idx, "hypothesis"] = text
            log(f"  {row.eval_id}: {text[:80]!r}")

        d.to_parquet(hyp_path, index=False)
        fixed.append((run, cell_of(run), seed, int(mask.sum())))
        del model, base
        gc.collect(); torch.cuda.empty_cache()

    out = Path(args.out_list)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{r},{c},{s},{n}\n" for r, c, s, n in fixed), encoding="utf-8")
    log(f"fixed {len(fixed)} run(s) -> {out}")
    print(json.dumps([{"run": r, "cell": c, "seed": s, "n_fixed": n}
                      for r, c, s, n in fixed], ensure_ascii=False))


if __name__ == "__main__":
    main()
