#!/usr/bin/env bash
# Đợi 10 job NLLB train xong rồi chấm COMET canonical + đẩy HF.
# Chạy ngầm:  nohup bash wait_and_score.sh >/dev/null 2>&1 &
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1

export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
export HF_REPO_ID="${HF_REPO_ID:-ntquang0410/nllb-tiki-campaign-1792}"
LOG="wait_and_score.log"
exec >>"$LOG" 2>&1

ts() { date -u +%FT%TZ; }
say() { echo "[$(ts)] $*"; }

say "=== wait_and_score start (repo=$HF_REPO_ID) ==="

# 1) Đợi đến khi không còn tiến trình train nào.
while pgrep -f 'tools/train_nllb[.]py' >/dev/null 2>&1; do
  n=$(pgrep -fc 'tools/train_nllb[.]py' 2>/dev/null || true)
  n=${n:-0}
  say "training in progress: $n job(s)"
  sleep 300
done
say "all training processes finished; chờ 120s để GPU nhả VRAM"
sleep 120


# 1b) SỬA HYP RỖNG TRƯỚC KHI CHẤM ĐIỂM (coverage phải 100%).
say "fix empty hyp BEFORE scoring"
rm -f reports/fixed_runs.txt
if ! python3 tools/fix_empty_hyp.py --out-list reports/fixed_runs.txt; then
  say "fix_empty_hyp FAILED — dừng, không chấm điểm"
  exit 1
fi
# Xoá artefact cũ (nếu có) để chắc chắn score lại từ hyp đã fix.
rm -f .artifacts/canonical/nllb_a_1792/seed*.parquet \
      .artifacts/canonical/nllb_a_1792/seed*.manifest.json \
      .artifacts/canonical/nllb_b_sub427_1792/seed*.parquet \
      .artifacts/canonical/nllb_b_sub427_1792/seed*.manifest.json
python3 - <<'PYEOF'
import glob, sys, pandas as pd
paths = sorted(glob.glob("runs/nllb_*/hyp_seed*.parquet"))
bad = []
for p in paths:
    d = pd.read_parquet(p)
    n = len(d)
    e = int(d.hypothesis.fillna("").astype(str).str.strip().eq("").sum())
    print(f"{p}: rows={n} empty={e}")
    if n != 858 or e != 0:
        bad.append((p, n, e))
if len(paths) != 10:
    bad.append(("hyp_count", len(paths), 10))
if bad:
    print("COVERAGE FAIL", bad)
    sys.exit(1)
print("COVERAGE 100% (10/10 run, 0 empty)")
PYEOF
if [ $? -ne 0 ]; then
  say "coverage != 100% — dừng, không chấm điểm"
  exit 1
fi
say "coverage 100% — bắt đầu chấm COMET"

score_one() {
  local run="$1" cell="$2" seed="$3" label="$4"
  local hyp="runs/$run/hyp_seed${seed}.parquet"
  local adapter="runs/$run/adapter_final"

  if [ ! -d "$adapter" ]; then
    say "SKIP $run: thiếu $adapter"
    return 1
  fi

  # 1) Hyp: dùng lại nếu trainer đã sinh đủ 858 dòng, nếu không thì infer lại.
  local rows=""
  if [ -s "$hyp" ]; then
    rows=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('$hyp')))" 2>/dev/null || true)
  fi
  if [ "$rows" != "858" ]; then
    say "INFER $run (hyp rows=${rows:-missing})"
    python3 tools/infer_nllb_adapter.py \
      --eval data/cleaned/eval_F_v2.parquet \
      --adapter "$adapter" \
      --base-model facebook/nllb-200-distilled-600M \
      --out "$hyp" --seed "$seed" --eval-max-seq 1792 --config-label "$label"
    rows=$(python3 -c "import pandas as pd;print(len(pd.read_parquet('$hyp')))" 2>/dev/null || echo 0)
  fi
  if [ "$rows" != "858" ]; then
    say "FAIL $run: hyp không đủ 858 dòng (rows=$rows)"
    return 1
  fi

  # 2) Chấm canonical (idempotent: bỏ qua nếu artefact đã có).
  local art=".artifacts/canonical/$cell/seed${seed}.parquet"
  if [ -s "$art" ]; then
    say "SCORE $cell seed $seed: đã có artefact, bỏ qua"
    return 0
  fi
  for attempt in 1 2 3; do
    say "SCORE $cell seed $seed (attempt $attempt)"
    if python3 tools/score_canonical.py \
        --cell "$cell" --seed "$seed" --hyp "$hyp" --compute-comet \
        --adapter-path "$adapter" \
        --base-model facebook/nllb-200-distilled-600M \
        --model "nllb-200-distilled-600M+lora" \
        --token-budget 4000000 \
        --note "MI300X 10-run campaign, max_seq=1792 eval_max_seq=1792, train split only"; then
      return 0
    fi
    say "SCORE FAIL $cell seed $seed (attempt $attempt); sleep 120"
    sleep 120
  done
  return 1
}

fail=0
for seed in 7 42 123 2024 2025; do
  score_one "nllb_a_s${seed}" "nllb_a_1792" "$seed" "nllb_a" || fail=$((fail + 1))
  score_one "nllb_b_s${seed}" "nllb_b_sub427_1792" "$seed" "nllb_b_sub427" || fail=$((fail + 1))
done
say "scoring done; failures=$fail"

# 3) Tổng hợp + đẩy HF.
python3 - <<'PY'
import json, os, glob
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi

ROOT = Path(".")
REPO = os.environ["HF_REPO_ID"]
cells = {"nllb_a_1792": "A_train natural (4.27M)",
         "nllb_b_sub427_1792": "B_train subsample 4.27M balanced"}
rows = []
for cell, desc in cells.items():
    for p in sorted(glob.glob(f".artifacts/canonical/{cell}/seed*.parquet")):
        d = pd.read_parquet(p)
        seed = int(p.split("seed")[-1].split(".")[0])
        a = d[(d.dataset == "1688") & d.hyp.fillna("").astype(str).str.strip().ne("")]
        t = d[(d.dataset == "tiki") & d.hyp.fillna("").astype(str).str.strip().ne("")]
        rows.append({
            "cell": cell, "description": desc, "seed": seed,
            "n": int(len(d)), "coverage": float(d.nonempty.mean()) if "nonempty" in d else None,
            "comet_da_1688": float(a.comet_da.mean()) if len(a) else None,
            "comet_qe_tiki": float(t.comet_qe.mean()) if len(t) else None,
            "bleu_1688": float(a.bleu.mean()) if len(a) else None,
            "chrf_1688": float(a.chrf.mean()) if len(a) else None,
        })
df = pd.DataFrame(rows)
out = {"cells": {}}
for cell in cells:
    sub = df[df["cell"] == cell]
    out["cells"][cell] = {
        "description": cells[cell],
        "seeds": sub.seed.tolist(),
        "comet_da_1688": {"mean": float(sub.comet_da_1688.mean()), "sd": float(sub.comet_da_1688.std(ddof=1)),
                           "values": dict(zip(sub.seed, sub.comet_da_1688))},
        "comet_qe_tiki": {"mean": float(sub.comet_qe_tiki.mean()), "sd": float(sub.comet_qe_tiki.std(ddof=1)),
                           "values": dict(zip(sub.seed, sub.comet_qe_tiki))},
    }
Path("reports/nllb_campaign_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

md = ["# NLLB-600M — 10-run campaign (max_seq=1792)", "",
      "Train split only (đã loại sản phẩm eval), budget 4M token (~0.936 epoch).", "",
      "| Cell | Seeds | COMET-da 1688 (mean ± sd) | COMET-QE Tiki (mean ± sd) |", "|---|---:|---:|---:|"]
for cell, v in out["cells"].items():
    md.append(f"| {cell} | {', '.join(map(str, v['seeds']))} | "
              f"{v['comet_da_1688']['mean']:.4f} ± {v['comet_da_1688']['sd']:.4f} | "
              f"{v['comet_qe_tiki']['mean']:.4f} ± {v['comet_qe_tiki']['sd']:.4f} |")
md += ["", "Per-seed:", "", df.to_markdown(index=False), ""]
Path("reports/NLLB_CAMPAIGN_SCORES.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
for cell in cells:
    folder = Path(".artifacts/canonical") / cell
    if folder.exists():
        api.upload_folder(folder_path=str(folder), path_in_repo=f"scores/{cell}",
                          repo_id=REPO, repo_type="model",
                          commit_message=f"scores {cell} (10-run campaign 1792)")
        print("pushed", cell)
for f in ["reports/NLLB_CAMPAIGN_SCORES.md", "reports/nllb_campaign_scores.json"]:
    api.upload_file(path_or_fileobj=f, path_in_repo=Path(f).name, repo_id=REPO,
                    repo_type="model", commit_message="campaign summary")
# hyp + manifest từng run
for run in sorted(glob.glob("runs/nllb_*_s*")):
    name = Path(run).name
    for f in glob.glob(f"{run}/hyp_seed*.parquet") + glob.glob(f"{run}/manifest.json") + glob.glob(f"{run}/run_seed*.json"):
        api.upload_file(path_or_fileobj=f, path_in_repo=f"hyps/{name}/{Path(f).name}",
                        repo_id=REPO, repo_type="model", commit_message=f"backup {name}")
print("HF push done")
PY

say "=== wait_and_score finished (failures=$fail) ==="
