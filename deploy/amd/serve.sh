#!/usr/bin/env bash
set -euo pipefail
docker exec -d rocm bash -lc 'cd /shared-docker && HF_HOME=/shared-docker/hf_cache API_KEY=$(cat /shared-docker/api_key.txt) ADAPTER=/shared-docker/adapters/adapter_natural_seed42 python3 /shared-docker/zhvi_server.py > /shared-docker/zhvi_server.log 2>&1'
echo "started"
