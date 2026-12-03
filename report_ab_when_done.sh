#!/usr/bin/env bash
# Gửi tóm tắt A/B ngay khi chấm xong, không chờ H2H3.
set -u
cd /mnt/scratch/workspace/eda_ecom || exit 1
OPENCODE_BIN="${OPENCODE_BIN:-/root/.opencode/bin/opencode}"
while true; do
  n=$(ls .artifacts/canonical/qwen4b_a_1792/seed*.parquet \
         .artifacts/canonical/qwen4b_b_1792/seed*.parquet 2>/dev/null | wc -l)
  if [ "$n" -ge 6 ] && [ -f reports/QWEN_CAMPAIGN_SCORES.md ]; then break; fi
  sleep 300
done
msg=$(python3 - <<'PY'
import json
from pathlib import Path
import numpy as np, pandas as pd

def q(cell):
    v=[]
    for s in (42,123,2024):
        p=Path(f'.artifacts/canonical/{cell}/seed{s}.parquet')
        if p.exists():
            d=pd.read_parquet(p); v.append(float(d[d.dataset=='1688'].comet_da.mean()))
    return v
qa,qb=q('qwen4b_a_1792'),q('qwen4b_b_1792')
try:
    d=json.loads(Path('reports/nllb_5seed_metrics.json').read_text())
    na=[float(r['A_da']) for r in d['per_seed']]; nb=[float(r['B_da']) for r in d['per_seed']]
except Exception:
    na,nb=[],[]
def f(v): return f"{np.mean(v):.4f} ± {np.std(v,ddof=1):.4f}" if len(v)>1 else (f"{v[0]:.4f}" if v else "—")
msg=(f"✅ Qwen A/B scoring hoàn tất. Qwen A: {f(qa)} | Qwen B: {f(qb)}. "
     f"NLLB A: {f(na)} | NLLB B: {f(nb)}. "
     f"Δ(Qwen−NLLB) A: {np.mean(qa)-np.mean(na):+.4f}, B: {np.mean(qb)-np.mean(nb):+.4f}. "
     "Đã push scores/hyps/adapters lên HF. Đọc QWEN_CAMPAIGN_SCORES.md để báo cáo.")
print(msg)
PY
)
echo "[$(date -u +%FT%TZ)] $msg" >> report_ab_done.log
if [ -x "$OPENCODE_BIN" ] && [ -n "${OPENCODE_SESSION_ID:-}" ]; then
  timeout 90 "$OPENCODE_BIN" run --session "$OPENCODE_SESSION_ID" --auto "$msg" >/dev/null 2>&1 &
fi
