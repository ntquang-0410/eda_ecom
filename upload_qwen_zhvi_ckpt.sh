#!/usr/bin/env bash
set -uo pipefail
ckpt="$1"; step="$2"
run="$(basename "$(dirname "$ckpt")")"
export HF_TOKEN="$(sed -n 's/^HF_TOKEN[[:space:]]*=[[:space:]]*//p' /content/zhvi/.env 2>/dev/null | tr -d '\r' | xargs)"
echo "[$(date -u +%FT%TZ)] upload $run step $step" >> /content/zhvi/upload.log
python3 - "$ckpt" "$run/step$step" <<'PY' >> /content/zhvi/upload.log 2>&1
import os,sys
from huggingface_hub import HfApi
ckpt,dest=sys.argv[1],sys.argv[2]
api=HfApi(token=os.environ.get('HF_TOKEN'))
repo='ntquang0410/qwen4b-zh-vi-campaign'
api.create_repo(repo,repo_type='model',private=True,exist_ok=True)
api.upload_folder(folder_path=ckpt,path_in_repo=dest,repo_id=repo,repo_type='model',
                  commit_message=f'ckpt {dest}',ignore_patterns=['README.md'])
print('uploaded',dest)
PY
