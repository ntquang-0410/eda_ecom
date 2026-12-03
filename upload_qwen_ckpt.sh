#!/usr/bin/env bash
# Upload 1 checkpoint Qwen lên HF: upload_qwen_ckpt.sh <ckpt_dir> <step>
set -uo pipefail
cd /mnt/scratch/workspace/eda_ecom || exit 1
export HF_TOKEN="$(grep -E '^HF_TOKEN=' ../.env | cut -d= -f2-)"
ckpt="$1"; step="$2"
run="$(basename "$(dirname "$ckpt")")"
echo "[$(date -u +%FT%TZ)] upload $run step $step -> qwen4b-tiki-campaign-1792" >> qwen_upload.log
python3 - "$ckpt" "$run/step$step" <<'PY' >> qwen_upload.log 2>&1
import os, sys
from huggingface_hub import HfApi
ckpt, dest = sys.argv[1], sys.argv[2]
repo = "ntquang0410/qwen4b-tiki-campaign-1792"
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=ckpt, path_in_repo=dest, repo_id=repo,
                  repo_type="model", commit_message=f"ckpt {dest}",
                  ignore_patterns=["README.md"])
print("uploaded", dest, flush=True)
PY
