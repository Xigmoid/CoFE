#!/usr/bin/env bash
# =============================================================================
# Multi-GPU launcher for the on-policy distillation recipe (v4).
#
#   GPU 0            -> in-process vLLM student sampler
#   GPU 1..N-1       -> DDP trainer
#   remote teacher   -> OpenAI-compatible API (see configs/paths.yaml)
#
# All training values come from configs/distill_v4.yaml (which references
# configs/paths.yaml).  Pass extra per-run overrides on the command line:
#
#   bash scripts/run_distill_v4.sh \
#       --config configs/distill_v4.yaml \
#       --set epochs=3 --set lr=1e-5
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${COFE_DISTILL_CONFIG:-configs/distill_v4.yaml}"

# ---------------------------------------------------------------- GPU discovery
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    if [[ "$n" -eq 0 ]]; then
        echo "[error] no GPUs detected (is nvidia-smi available?)" >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES=$(seq -s',' 0 $((n - 1)))
    export CUDA_VISIBLE_DEVICES
    NUM_GPUS=$n
else
    IFS=',' read -ra _PHYS <<<"$CUDA_VISIBLE_DEVICES"
    NUM_GPUS=${#_PHYS[@]}
fi

if (( NUM_GPUS < 2 )); then
    echo "[error] need >= 2 visible GPUs, found ${NUM_GPUS}" >&2
    echo "        (GPU 0 hosts the vLLM sampler, the rest run the DDP trainer)" >&2
    exit 1
fi

WORLD_SIZE=$((NUM_GPUS - 1))
echo "[gpu  ] ${NUM_GPUS} visible GPU(s); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[gpu  ]   cuda:0              -> in-proc vLLM student sampler"
echo "[gpu  ]   cuda:1..$((NUM_GPUS-1))  -> DDP trainer (nproc=${WORLD_SIZE})"

# ---------------------------------------------------------------- preflight
MANIFEST=$(python3 - "$CONFIG" <<'PY'
import sys
from cofe.config import load_stage_config
cfg = load_stage_config(sys.argv[1])
print(cfg.get("manifest", ""))
PY
)
if [[ -z "$MANIFEST" ]] || [[ ! -e "$MANIFEST" ]]; then
    echo "[error] manifest not found: '${MANIFEST:-<unset>}'" >&2
    echo "        Set paths.data.manifest in configs/paths.yaml and run" >&2
    echo "        scripts/prepare_dataset.py first." >&2
    exit 1
fi

TEACHER_URL=$(python3 - "$CONFIG" <<'PY'
import sys
from cofe.config import load_stage_config
cfg = load_stage_config(sys.argv[1])
print(cfg.get("teacher_base_url", ""))
PY
)
if command -v curl >/dev/null 2>&1 && [[ -n "$TEACHER_URL" ]]; then
    if curl -fsS --max-time 10 "${TEACHER_URL%/}/models" >/dev/null 2>&1; then
        echo "[teach] teacher server reachable at ${TEACHER_URL}"
    else
        echo "[warn ] cannot reach teacher server at ${TEACHER_URL}" >&2
        echo "        make sure it is running (scripts/serve_teacher.sh) before training" >&2
    fi
fi

# ---------------------------------------------------------------- launch
if ! command -v python3 >/dev/null 2>&1; then
    echo "[error] python3 not found in PATH" >&2
    exit 1
fi
if ! command -v torchrun >/dev/null 2>&1; then
    echo "[error] torchrun not found (pip install torch>=1.10)" >&2
    exit 1
fi

MASTER_PORT=$(python3 - "$CONFIG" <<'PY'
import sys
from cofe.config import load_stage_config
print(load_stage_config(sys.argv[1]).get("master_port", "29501"))
PY
)

echo "[cfg  ] ${CONFIG}"
exec torchrun \
    --nproc_per_node="$WORLD_SIZE" \
    --master_port="$MASTER_PORT" \
    scripts/distill_v4.py \
    --config "$CONFIG" \
    "$@"
