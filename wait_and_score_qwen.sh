#!/usr/bin/env bash
# Chờ 11 job Qwen xong -> fix hyp rỗng -> coverage 100% -> chấm COMET -> push HF.
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1

export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
export HF_REPO_ID="ntquang0410/qwen4b-tiki-campaign-1792"
LOG="wait_and_score_qwen.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }

# run|dataset|config|seed|cell
SPECS=(
  "qwen4b_a_s7|A|natural|7|qwen4b_a_1792"
  "qwen4b_a_s42|A|natural|42|qwen4b_a_1792"
  "qwen4b_a_s123|A|natural|123|qwen4b_a_1792"
  "qwen4b_a_s2024|A|natural|2024|qwen4b_a_1792"
  "qwen4b_a_s2025|A|natural|2025|qwen4b_a_1792"
  "qwen4b_b_s7|B|balanced|7|qwen4b_b_1792"
  "qwen4b_b_s42|B|balanced|42|qwen4b_b_1792"
  "qwen4b_b_s123|B|balanced|123|qwen4b_b_1792"
  "qwen4b_b_s2024|B|balanced|2024|qwen4b_b_1792"
  "qwen4b_b_s2025|B|balanced|2025|qwen4b_b_1792"
  "qwen4b_h2h3_ablation_s42|H|natural|42|qwen4b_h2h3_ablation"
)

say "=== wait_and_score_qwen start ==="
while pgrep -f 'train_weight_quota_gpu[.]py' >/dev/null 2>&1; do
  n=$(pgrep -f 'train_weight_quota_gpu[.]py' | grep -v 'bash -c' | wc -l)
  say "training: $n job(s)"
  sleep 300
done
say "all training done; chờ 120s"
sleep 120

# 1) Fix empty hyp trước khi chấm.
for spec in "${SPECS[@]}"; do
  IFS='|' read -r run ds cfg seed cell <<<"$spec"
  hyp="runs/$run/hyp_${cfg}_seed${seed}.parquet"
  adapter="runs/$run/adapter_${cfg}_seed${seed}"
  if [ ! -s "$hyp" ]; then
    say "MISS hyp $hyp"
    continue
  fi
  e=$(python3 -c "import pandas as pd;d=pd.read_parquet('$hyp');print(int(d.hypothesis.fillna('').astype(str).str.strip().eq('').sum()))" 2>/dev/null || echo 1)
  if [ "$e" -gt 0 ]; then
    say "FIX $run ($e empty)"
    python3 tools/fix_empty_hyp_qwen.py --hyp "$hyp" --adapter "$adapter" \
      --eval data/cleaned/eval_F_v2.parquet --model /mnt/scratch/models/Qwen3-4B \
      --eval-max-seq 1792 || say "FIX FAIL $run"
  fi
done

# 2) Coverage gate 11/11, 858 dòng, 0 empty.
python3 - <<'PY'
import glob, sys, pandas as pd
paths = sorted(glob.glob("runs/qwen4b_*/hyp_*_seed*.parquet"))
bad = []
for p in paths:
    d = pd.read_parquet(p)
    n = len(d)
    e = int(d.hypothesis.fillna("").astype(str).str.strip().eq("").sum())
    print(f"{p}: rows={n} empty={e}")
    if n != 858 or e != 0:
        bad.append((p, n, e))
if len(paths) != 11:
    bad.append(("hyp_count", len(paths), 11))
if bad:
    print("COVERAGE FAIL", bad); sys.exit(1)
print("COVERAGE 100% (11/11, 0 empty)")
PY
if [ $? -ne 0 ]; then
  say "coverage != 100% — dừng, không chấm"
  exit 1
fi

# 3) Chấm canonical.
rm -f .artifacts/canonical/qwen4b_a_1792/seed*.parquet .artifacts/canonical/qwen4b_a_1792/seed*.manifest.json \
      .artifacts/canonical/qwen4b_b_1792/seed*.parquet .artifacts/canonical/qwen4b_b_1792/seed*.manifest.json \
      .artifacts/canonical/qwen4b_h2h3_ablation/seed*.parquet .artifacts/canonical/qwen4b_h2h3_ablation/seed*.manifest.json
fail=0
for spec in "${SPECS[@]}"; do
  IFS='|' read -r run ds cfg seed cell <<<"$spec"
  hyp="runs/$run/hyp_${cfg}_seed${seed}.parquet"
  adapter="runs/$run/adapter_${cfg}_seed${seed}"
  say "SCORE $cell seed $seed"
  python3 tools/score_canonical.py --cell "$cell" --seed "$seed" --hyp "$hyp" \
    --compute-comet --adapter-path "$adapter" --base-model /mnt/scratch/models/Qwen3-4B \
    --model "Qwen3-4B+lora" --token-budget 4000000 \
    --note "Qwen3-4B 5-seed campaign, max_seq/eval_max_seq=1792, train-only data" || fail=$((fail+1))
done
say "scoring done; failures=$fail"

# 4) Push scores/hyps/adapters + summary.
python3 - <<'PY'
import glob, json, os
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi

ROOT = Path(".")
REPO = os.environ["HF_REPO_ID"]
SPECS = [
 ("qwen4b_a_s7","natural",7,"qwen4b_a_1792"),("qwen4b_a_s42","natural",42,"qwen4b_a_1792"),
 ("qwen4b_a_s123","natural",123,"qwen4b_a_1792"),("qwen4b_a_s2024","natural",2024,"qwen4b_a_1792"),
 ("qwen4b_a_s2025","natural",2025,"qwen4b_a_1792"),
 ("qwen4b_b_s7","balanced",7,"qwen4b_b_1792"),("qwen4b_b_s42","balanced",42,"qwen4b_b_1792"),
 ("qwen4b_b_s123","balanced",123,"qwen4b_b_1792"),("qwen4b_b_s2024","balanced",2024,"qwen4b_b_1792"),
 ("qwen4b_b_s2025","balanced",2025,"qwen4b_b_1792"),
 ("qwen4b_h2h3_ablation_s42","natural",42,"qwen4b_h2h3_ablation"),
]
rows=[]
for run,cfg,seed,cell in SPECS:
    p=Path(f".artifacts/canonical/{cell}/seed{seed}.parquet")
    if not p.exists(): continue
    d=pd.read_parquet(p)
    a=d[(d.dataset=="1688")]; t=d[(d.dataset=="tiki")]
    rows.append({"run":run,"cell":cell,"seed":seed,
                 "comet_da_1688":float(a.comet_da.mean()),
                 "comet_qe_tiki":float(t.comet_qe.mean()),
                 "coverage":float(d.nonempty.mean())})
df=pd.DataFrame(rows)
md=["# Qwen3-4B — 5 seed + H2/H3 ablation (canonical 858, max_seq 1792)","",
    "| Run | Cell | Seed | COMET-da 1688 | COMET-QE Tiki | Coverage |","|---|---|---:|---:|---:|---:|"]
for r in rows:
    md.append(f"| {r['run']} | {r['cell']} | {r['seed']} | {r['comet_da_1688']:.4f} | {r['comet_qe_tiki']:.4f} | {r['coverage']*100:.1f}% |")
md += ["","Per-cell mean ± sd:",""]
for cell in df.cell.unique():
    s=df[df.cell==cell]
    md.append(f"- **{cell}**: COMET-da {s.comet_da_1688.mean():.4f} ± {s.comet_da_1688.std(ddof=1) if len(s)>1 else 0:.4f}; "
              f"QE {s.comet_qe_tiki.mean():.4f} ± {s.comet_qe_tiki.std(ddof=1) if len(s)>1 else 0:.4f}")
Path("reports/QWEN_CAMPAIGN_SCORES.md").write_text("\n".join(md)+"\n", encoding="utf-8")
print("\n".join(md))

api=HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
for cell in df.cell.unique():
    folder=Path(".artifacts/canonical")/cell
    if folder.exists():
        api.upload_folder(folder_path=str(folder), path_in_repo=f"scores/{cell}",
                          repo_id=REPO, repo_type="model", commit_message=f"scores {cell}")
for run,cfg,seed,cell in SPECS:
    for p in [f"runs/{run}/hyp_{cfg}_seed{seed}.parquet",
              f"runs/{run}/run_{cfg}_seed{seed}.json",
              f"runs/{run}/run_manifest_{cfg}_seed{seed}.json"]:
        if Path(p).exists():
            api.upload_file(path_or_fileobj=p, path_in_repo=f"hyps/{run}/{Path(p).name}",
                            repo_id=REPO, repo_type="model", commit_message=f"backup {run}")
    ad=Path(f"runs/{run}/adapter_{cfg}_seed{seed}")
    if ad.exists():
        api.upload_folder(folder_path=str(ad), path_in_repo=f"{run}/final",
                          repo_id=REPO, repo_type="model", commit_message=f"final {run}")
for p in ["reports/QWEN_CAMPAIGN_SCORES.md"]:
    if Path(p).exists():
        api.upload_file(path_or_fileobj=p, path_in_repo=Path(p).name, repo_id=REPO,
                        repo_type="model", commit_message="qwen summary")
print("HF push done")
PY

say "=== wait_and_score_qwen finished (failures=$fail) ==="
