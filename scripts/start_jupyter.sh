#!/usr/bin/env bash
# Start JupyterLab for the notebook and the Jupyter MCP server.
# The MCP configuration expects http://127.0.0.1:8889 with token mcplab3.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${JUPYTER_PORT:-8889}"
TOKEN="${JUPYTER_TOKEN:-mcplab3}"

cd "$REPO_DIR"
exec uv run jupyter lab \
    --no-browser \
    --ip 127.0.0.1 \
    --port "$PORT" \
    --IdentityProvider.token="$TOKEN" \
    --ServerApp.password="" \
    --ServerApp.root_dir="$REPO_DIR"
