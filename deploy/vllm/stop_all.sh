#!/usr/bin/env bash
# Stop vLLM, proxy and tunnel (does not stop the Colab session).
set -uo pipefail
pkill -f '[u]vicorn proxy:app' 2>/dev/null || true
pkill -f '[v]llm.entrypoints.openai.api_server' 2>/dev/null || true
pkill -f 'cloudflared tunnel --url http://localhost:8000' 2>/dev/null || true
echo "stopped vLLM / proxy / cloudflared"
