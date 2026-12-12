#!/usr/bin/env bash
# Deploy the saved vLLM setup from this folder to /content/vllm and start it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/content/vllm}"
mkdir -p "$ROOT"
cp "$HERE/proxy.py" "$HERE/launch_proxy.py" "$HERE/start_vllm.sh" \
   "$HERE/start_tunnel.sh" "$HERE/stop_all.sh" "$HERE/test_api.py" "$HERE/README.md" "$ROOT/"
chmod +x "$ROOT"/*.sh
bash "$ROOT/setup.sh"
