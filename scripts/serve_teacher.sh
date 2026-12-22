#!/usr/bin/env bash
# =============================================================================
# Serve the CoFE teacher model behind an OpenAI-compatible API (vLLM).
#
# The endpoint URL / model name live in configs/paths.yaml
# (paths.teacher_api.*).  This script reads them from there, so callers
# only need this one command:
#
#   bash scripts/serve_teacher.sh [--set paths.teacher_api.model_name=...]
#
# Any extra arguments are forwarded to `vllm serve` verbatim, e.g.
#
#   bash scripts/serve_teacher.sh -- --tensor-parallel-size 2
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${COFE_PATHS_CONFIG:-configs/paths.yaml}"

read -r MODEL_PATH MODEL_NAME PORT < <(python3 - "$CONFIG" "$@" <<'PY'
import sys
from cofe.config import load_paths, _split_override

paths = load_paths(sys.argv[1])
teacher = paths["paths"]["teacher_api"]

# allow transient overrides: --set paths.teacher_api.model_name=xxx
args = sys.argv[2:]
for i, tok in enumerate(args):
    if tok == "--set":
        key, val = _split_override(args[i + 1])
    elif tok.startswith("--set="):
        key, val = _split_override(tok.split("=", 1)[1])
    else:
        continue
    node = teacher
    parts = key.replace("paths.teacher_api", "").strip(".").split(".")
    for p in parts[:-1]:
        node = node[p]
    if parts[-1]:
        node[parts[-1]] = val

url = teacher.get("base_url", "http://localhost:8000/v1")
port = url.rstrip("/").rsplit(":", 1)[-1].split("/")[0] or "8000"
name = teacher.get("model_name") or "teacher"
model_path = paths["paths"]["models"].get("teacher", "")
print(model_path, name, port)
PY
)

if [[ -z "$MODEL_PATH" || ! -d "$MODEL_PATH" ]]; then
    echo "[error] teacher model path not set or missing: '${MODEL_PATH:-<unset>}'" >&2
    echo "        Set paths.models.teacher in ${CONFIG}." >&2
    exit 1
fi
if [[ "$MODEL_NAME" == "<"* ]]; then
    echo "[error] paths.teacher_api.model_name is still a placeholder in ${CONFIG}." >&2
    exit 1
fi

echo "[serve] model      : ${MODEL_PATH}"
echo "[serve] served as  : ${MODEL_NAME}"
echo "[serve] port       : ${PORT}"

exec vllm serve "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --port "$PORT" \
    "$@"
