#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sinh kernel cho kế hoạch Phase A (NLLB A/Bsub + 4B token-milestone controls).

Dùng:
  python kaggle/campaign_plan/build.py            # sinh tất cả
  python kaggle/campaign_plan/build.py push <key> # push 1 job
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "kaggle/campaign_plan"

TOKENS = {"01": "nguynthanhquang", "02": "anhtamxinhdep", "03": "nadsa091", "04": "trinhnhatanh"}

COMMON = """import json, os, shutil, subprocess, sys
from pathlib import Path
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
assert torch.cuda.is_available(), 'no GPU'
p = torch.cuda.get_device_properties(0); print('gpu', p.name, round(p.total_memory/1e9,1), 'GB')
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'], capture_output=True)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
"""

NLLB_CELL = """DATA = None
for c in Path('/kaggle/input').rglob('{units}'):
    DATA = c.parent; break
TOOLS = None
for c in Path('/kaggle/input').rglob('train_nllb.py'):
    TOOLS = c.parent; break
MODEL = None
for cfg in Path('/kaggle/input').rglob('config.json'):
    try: d = json.loads(cfg.read_text())
    except Exception: continue
    if d.get('model_type') == 'm2m_100' or 'M2M100' in str(d.get('architectures')):
        MODEL = str(cfg.parent); break
assert DATA and TOOLS and MODEL, (DATA, TOOLS, MODEL)
print('DATA', DATA, '| TOOLS', TOOLS, '| MODEL', MODEL)
OUT = Path('/kaggle/working/out'); OUT.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, str(TOOLS/'train_nllb.py'),
       '--units', str(DATA/'{units}'), '--sample', str(DATA/'{sample}'),
       '--eval', str(DATA/'{eval}'), '--model', MODEL, '--out', str(OUT),
       '--seed', '{seed}', '--steps', '500', '--save-every', '25']
print('RUN', ' '.join(cmd), flush=True)
subprocess.run(cmd, check=True)
src = OUT/f'hyp_seed{seed}.parquet'
if src.exists(): src.rename(OUT/'hyp_{key}.parquet')
print('DONE')
"""

Q4B_CELL = """DATA = None
for c in Path('/kaggle/input').rglob('units_A.parquet'):
    DATA = c.parent; break
ROOT = Path('/kaggle/working/matrix_data'); ROOT.mkdir(parents=True, exist_ok=True)
for n in ('A','B'):
    (ROOT/('processed_' + n)).mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATA/f'units_{n}.parquet', ROOT/f'processed_{n}/units.parquet')
    shutil.copy2(DATA/f'eval_{n}.parquet', ROOT/f'eval_{n}.parquet')
    shutil.copy2(DATA/f'meta_{n}.json', ROOT/f'meta_{n}.json')
TOOLS = None
for c in Path('/kaggle/input').rglob('train_weight_quota_gpu.py'):
    try:
        if 'eval-max-seq' in c.read_text(): TOOLS = c.parent; break
    except Exception: continue
MODEL = None
for cfg in Path('/kaggle/input').rglob('config.json'):
    try: d = json.loads(cfg.read_text())
    except Exception: continue
    if d.get('hidden_size') == 2560 and d.get('num_hidden_layers') == 36:
        MODEL = str(cfg.parent); break
assert DATA and TOOLS and MODEL, (DATA, TOOLS, MODEL)
print('DATA', DATA, '| TOOLS', TOOLS, '| MODEL', MODEL)
OUT = Path('/kaggle/working/out'); OUT.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, str(TOOLS/'train_weight_quota_gpu.py'),
       '--dataset','A','--data-root',str(ROOT),'--out',str(OUT),
       '--model',MODEL,'--seed','42','--tokens','{tokens}','--steps','{steps}',
       '--configs','natural','--micro-batch','2','--max-seq','1792',
       '--eval-max-seq','1792','--dtype','bf16','--save-every','25']
print('RUN', ' '.join(cmd), flush=True)
subprocess.run(cmd, check=True)
src = OUT/'hyp_natural_seed42.parquet'
if src.exists(): src.rename(OUT/'hyp_{key}.parquet')
print('DONE')
"""


def nb(cells):
    return {"cells": [{"cell_type": "markdown", "metadata": {},
                       "source": f"# {cells[0]}\n".splitlines(keepends=True)},
                      {"cell_type": "code", "metadata": {}, "source": COMMON.splitlines(keepends=True),
                       "outputs": [], "execution_count": None},
                      {"cell_type": "code", "metadata": {}, "source": cells[1].splitlines(keepends=True),
                       "outputs": [], "execution_count": None}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


JOBS = {}

# NLLB A: seed 123, 2024 trên acc04
for seed in (123, 2024):
    key = f"nllb_A_s{seed}"
    JOBS[key] = {
        "acc": "04", "hours": 7.1,
        "meta": {"id": f"trinhnhatanh/tiki-nllb-a-s{seed}", "title": f"Tiki Nllb A S{seed}",
                 "code_file": "k.ipynb", "language": "python", "kernel_type": "notebook",
                 "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                 "dataset_sources": ["trinhnhatanh/nllb-campaign-data",
                                     "trinhnhatanh/tiki-matrix-tools-v2"],
                 "kernel_sources": [], "model_sources": ["amritha18/nllb-200-distilled-600m/Transformers/600m/1"],
                 "competition_sources": ["gemma-4-developer-agent"], "machine_shape": "NvidiaL4"},
        "cells": (f"NLLB A-natural seed {seed}",
                  NLLB_CELL.replace("{units}", "units_A.parquet")
                  .replace("{sample}", f"sample_A_natural_seed{seed}.parquet")
                  .replace("{eval}", "eval_A.parquet").replace("{seed}", str(seed))
                  .replace("{key}", key)),
    }

# NLLB B subsample: seed 123, 2024 trên acc04
for seed in (123, 2024):
    key = f"nllb_Bsub_s{seed}"
    JOBS[key] = {
        "acc": "04", "hours": 5.9,
        "meta": {"id": f"trinhnhatanh/tiki-nllb-bsub-s{seed}", "title": f"Tiki Nllb Bsub S{seed}",
                 "code_file": "k.ipynb", "language": "python", "kernel_type": "notebook",
                 "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                 "dataset_sources": ["trinhnhatanh/nllb-campaign-data",
                                     "trinhnhatanh/tiki-matrix-tools-v2"],
                 "kernel_sources": [], "model_sources": ["amritha18/nllb-200-distilled-600m/Transformers/600m/1"],
                 "competition_sources": ["gemma-4-developer-agent"], "machine_shape": "NvidiaL4"},
        "cells": (f"NLLB B subsample seed {seed}",
                  NLLB_CELL.replace("{units}", "units_B_sub4842.parquet")
                  .replace("{sample}", f"sample_B_sub4842_balanced_seed{seed}.parquet")
                  .replace("{eval}", "eval_B.parquet").replace("{seed}", str(seed))
                  .replace("{key}", key)),
    }

# 4B A-natural token milestones
for tok, steps, key in ((500_000, 63, "q4b_ctrl_0.5M"), (2_000_000, 250, "q4b_ctrl_2.0M")):
    acc = "01" if tok == 500_000 else "04"
    owner = TOKENS[acc]
    JOBS[key] = {
        "acc": acc, "hours": 2.5 if tok == 500_000 else 6.2,
        "meta": {"id": f"{owner}/{key.replace('_','-')}-1792", "title": key,
                 "code_file": "k.ipynb", "language": "python", "kernel_type": "notebook",
                 "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                 "dataset_sources": [f"{owner}/tiki-matrix-data", f"{owner}/tiki-matrix-tools-v2"],
                 "kernel_sources": [], "model_sources": ["qwen-lm/qwen-3/Transformers/4b/1"],
                 "competition_sources": ["gemma-4-developer-agent"],
                 "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
                 "machine_shape": "NvidiaL4"},
        "cells": (f"Qwen3-4B A-natural @ {tok/1e6}M token",
                  Q4B_CELL.replace("{tokens}", str(tok)).replace("{steps}", str(steps))
                  .replace("{key}", key)),
    }


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    for key, j in JOBS.items():
        d = BASE / key
        d.mkdir(parents=True, exist_ok=True)
        (d / "k.ipynb").write_text(json.dumps(nb(j["cells"]), ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(j["meta"], indent=2), encoding="utf-8")
    print("built", len(JOBS), "jobs:", ", ".join(f"{k}({v['acc']},{v['hours']}h)" for k, v in JOBS.items()))
    if len(sys.argv) > 2 and sys.argv[1] == "push":
        key = sys.argv[2]
        j = JOBS[key]
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(BASE / key)],
                           capture_output=True, text=True, env={**__import__("os").environ,
                                                                "KAGGLE_API_TOKEN": Path(f"/root/.kaggle_{j['acc']}/access_token").read_text().strip()})
        print(key, r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1])


if __name__ == "__main__":
    main()
