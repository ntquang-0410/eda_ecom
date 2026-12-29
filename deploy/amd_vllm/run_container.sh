#!/usr/bin/env bash
set -euo pipefail
docker rm -f vllm 2>/dev/null || true
docker run -d --name vllm \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=16g \
  -v /shared-docker:/shared-docker -p 8000:8000 \
  -e HF_HOME=/shared-docker/hf_cache \
  --entrypoint bash \
  rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0 \
  -lc 'bash /shared-docker/start_stack_vllm.sh'
