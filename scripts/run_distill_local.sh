#!/usr/bin/env bash
# =============================================================================
# Launcher for the local-teacher distillation variant (scripts/distill_local.py):
# teacher and student both live on local GPUs — no remote API needed.
#
# All values come from configs/distill_local.yaml (which references
# configs/paths.yaml). Per-run overrides pass straight through:
#
#   bash scripts/run_distill_local.sh --set distributed=true --set student_gpus=0,1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${COFE_DISTILL_LOCAL_CONFIG:-configs/distill_local.yaml}"

# ---------------------------------------------------------------- preflight
read -r MANIFEST STUDENT_MODEL < <(python3 - "$CONFIG" <<'PY'
import sys
from cofe.config import load_stage_config
cfg = load_stage_config(sys.argv[1])
print(cfg.get("manifest", ""), cfg.get("student_model", ""))
PY
)
if [[ -z "$MANIFEST" ]] || [[ ! -e "$MANIFEST" ]]; then
    echo "[error] manifest not found: '${MANIFEST:-<unset>}'" >&2
    echo "        Set paths.data.manifest in configs/paths.yaml and run" >&2
    echo "        scripts/prepare_dataset.py first." >&2
    exit 1
fi
if [[ -z "$STUDENT_MODEL" ]] || [[ ! -d "$STUDENT_MODEL" ]]; then
    echo "[error] student model path not set or missing: '${STUDENT_MODEL:-<unset>}'" >&2
    echo "        Set paths.models.student in ${CONFIG} / configs/paths.yaml." >&2
    exit 1
fi

mkdir -p "$(python3 - "$CONFIG" <<'PY'
import sys
from cofe.config import load_stage_config
print(load_stage_config(sys.argv[1]).get("output_dir", "runs/distill_local"))
PY
)"

echo "============================================================"
echo "[mode ] local-teacher distillation (teacher + student on this node)"
echo "[cfg  ] ${CONFIG}"
echo "[mdl  ] student=${STUDENT_MODEL}"
echo "[out  ] see output_dir in ${CONFIG}"
echo "============================================================"

exec python3 scripts/distill_local.py \
    --config "$CONFIG" \
    "$@"
