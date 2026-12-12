#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final clean eval zh->vi: left padding, regex cleaning, retry empty outputs."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from tpu_weight_train import build_prompt  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_text(text: str) -> str:
    t = str(text or "").replace("\r", " ").strip()
    t = re.sub(r"<\|im_start\|>\s*(system|user|assistant)?\s*", " ", t, flags=re.I)
    t = re.sub(r"<\|im_end\|>", " ", t)
    t = re.sub(r"<\|endoftext\|>", " ", t)
    t = re.sub(r"<think\b[^>]*>.*?</think\b[^>]*>", " ", t, flags=re.S | re.I)
    t = re.sub(r"</?think\b[^>]*>?", " ", t, flags=re.I)
    for _ in range(3):
        t = re.sub(r"^\s*(system|assistant|user)\s*[:\n]\s*", "", t, flags=re.I)
    t = re.sub(r"^\s*(system|assistant|user)\b\s*", "", t, flags=re.I)
    t = re.sub(r"^[\s:;,\-–—]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def generate_group(model, tok, prompts, max_new: int, min_new: int = 0,
                   max_len: int = 1536, batch_size: int = 4):
    order = sorted(range(len(prompts)),
                   key=lambda i: len(tok(prompts[i], add_special_tokens=False).input_ids))
    out: list[str] = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=int(max_new),
                                 min_new_tokens=int(min_new), do_sample=False,
                                 eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idxs, texts):
            out[i] = text
    return out


def eval_frame(path: Path, ref_col: str) -> pd.DataFrame:
    d = pd.read_parquet(path).copy()
    d["eval_id"] = d.eval_id.astype(str)
    ref = d[ref_col] if ref_col in d.columns else d["reference"]
    d["reference"] = ref.fillna("").astype(str)
    d["source"] = d.source.fillna("").astype(str)
    if "max_new" not in d.columns:
        d["max_new"] = 256
    d["max_new"] = d.max_new.fillna(256).astype(int)
    return d.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="/content/zhvi/Qwen3-4B")
    ap.add_argument("--out-dir", default="/content/zhvi/runs/zhvi_eval_clean")
    ap.add_argument("--eval-standard", default="/content/zhvi/data/cleaned/eval_1688_zh_vi.parquet")
    ap.add_argument("--eval-super", default="/content/zhvi/data/cleaned/eval_1688_super_vi.parquet")
    ap.add_argument("--eval-max-seq", type=int, default=1536)
    ap.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=Path(args.model).exists())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    log(f"padding_side={tok.padding_side} pad_token={tok.pad_token!r}")

    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=Path(args.model).exists(), low_cpu_mem_usage=True).to("cuda").eval()
    model = PeftModel.from_pretrained(base, args.ckpt).eval()
    model.config.use_cache = True
    log(f"adapter {args.ckpt}")

    sets = [("standard", eval_frame(Path(args.eval_standard), "reference")),
            ("super", eval_frame(Path(args.eval_super), "target"))]
    hyps: dict[str, pd.DataFrame] = {}
    for name, frame in sets:
        log(f"infer {name}: {len(frame)} rows")
        prompts = [build_prompt(tok, s) for s in frame.source]
        raw = [""] * len(frame)
        for max_new, idxs in frame.groupby("max_new").groups.items():
            idxs = list(idxs)
            log(f"{name}: max_new={max_new} rows={len(idxs)}")
            texts = generate_group(model, tok, [prompts[i] for i in idxs],
                                   int(max_new), 0, args.eval_max_seq)
            for i, text in zip(idxs, texts):
                raw[i] = text
        clean = [clean_text(t) for t in raw]
        retry = [i for i, t in enumerate(clean) if len(t) < 3]
        log(f"{name}: retry empty/short = {len(retry)}")
        for i in retry:
            base_new = int(frame.loc[i, "max_new"])
            for max_new, min_new in ((min(1024, max(128, base_new * 2)), 8), (768, 16)):
                text = generate_group(model, tok, [prompts[i]], max_new, min_new,
                                      args.eval_max_seq, batch_size=1)[0]
                cand = clean_text(text)
                if len(cand) >= 3:
                    clean[i] = cand
                    break
        out = frame[["eval_id", "dataset", "pair_type", "source", "reference", "max_new"]].copy()
        out["hypothesis_raw"] = raw
        out["hypothesis"] = clean
        out["empty_flag"] = [len(t.strip()) == 0 for t in clean]
        out.to_parquet(out_dir / f"hyp_{name}_clean.parquet", index=False)
        hyps[name] = out
        log(f"{name}: empty={int(out.empty_flag.sum())}/{len(out)}")

    del model, base
    torch.cuda.empty_cache()

    log("load COMET-da")
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model(args.comet_model))
    summary: dict[str, dict] = {}
    for name, out in hyps.items():
        data = [{"src": s, "mt": m, "ref": r}
                for s, m, r in zip(out.source, out.hypothesis, out.reference)]
        res = comet.predict(data, batch_size=16, gpus=1, progress_bar=False)
        per = out[["eval_id", "dataset", "pair_type", "hypothesis", "reference"]].copy()
        per["comet_da"] = [float(x) for x in res.scores]
        per.to_parquet(out_dir / f"comet_{name}_clean.parquet", index=False)
        by_type = per.groupby("pair_type").comet_da.mean().round(4).to_dict()
        summary[name] = {
            "rows": int(len(per)), "comet_da": round(float(res.system_score), 4),
            "empty_hyp": int(out.empty_flag.sum()),
            "by_pair_type": {str(k): float(v) for k, v in by_type.items()},
            "pct_ge_0_8": round(100 * float((per.comet_da >= 0.8).mean()), 2),
            "ref_len": round(float(out.reference.str.len().mean()), 1),
            "hyp_len": round(float(out.hypothesis.str.len().mean()), 1),
        }
        log(f"COMET-da {name}: {summary[name]['comet_da']} ({len(per)} rows)")

    (out_dir / "score_report_clean.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Final clean eval zh→vi — Qwen3-4B LoRA (seed 42)", "",
          "Inference: `padding_side='left'`, `pad_token=eos`, regex-cleaned, retry empty with `min_new_tokens`.",
          "", "| Tập | Dòng | COMET-da | Empty | ≥0.8 | Ref len | Hyp len |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary.items():
        md.append(f"| {name} | {s['rows']} | **{s['comet_da']:.4f}** | {s['empty_hyp']} | "
                  f"{s['pct_ge_0_8']:.2f}% | {s['ref_len']:.1f} | {s['hyp_len']:.1f} |")
    md += ["", "## Theo pair_type", ""]
    for name, s in summary.items():
        md.append(f"- **{name}**: " + ", ".join(f"{k}={v:.4f}" for k, v in s["by_pair_type"].items()))
    md += ["", "Model chấm: `Unbabel/wmt22-comet-da`. Greedy decoding, max_seq=1536.", ""]
    (out_dir / "SCORE_REPORT_CLEAN.md").write_text("\n".join(md), encoding="utf-8")
    log(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
