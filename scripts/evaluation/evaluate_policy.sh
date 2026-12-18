#!/usr/bin/env bash
# Run on an allocated compute node; this script does not request resources.
#
# Required:
#   CHECKPOINT_PATH=/abs/path/to/checkpoint.ckpt \
#     bash scripts/evaluation/evaluate_policy.sh
#
# Optional example:
#   CHECKPOINT_PATH=/abs/path/to/checkpoint.ckpt \
#   TRAIN_RUN_SUBDIR=09.02_12.00 \
#   BATCH_SIZE=8 NUM_WORKERS=4 \
#     bash scripts/evaluation/evaluate_policy.sh

set -euo pipefail

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
die() { log "ERROR: $*"; exit 1; }

hydra_escape_ckpt_path() {
  printf '%s' "$1" | sed 's/=/\\=/g'
}

sanitize_path_component() {
  local value="$1"
  value="${value##*/}"
  value="${value%.ckpt}"
  value="${value//\//_}"
  value="${value// /_}"
  value="${value//=/-}"
  printf '%s' "${value}"
}

default_eval_output_dir() {
  local exp_root="$1"
  local agent_name="$2"
  local train_run_subdir="$3"
  local checkpoint_path="$4"
  local agent_tag
  local run_tag
  local ckpt_tag

  agent_tag="$(sanitize_path_component "${agent_name}")"
  ckpt_tag="$(sanitize_path_component "${checkpoint_path}")"
  if [[ -n "${train_run_subdir}" ]]; then
    run_tag="$(sanitize_path_component "${train_run_subdir}")"
    printf '%s/scaledrive/%s/%s/eval/%s' \
      "${exp_root%/}" "${agent_tag}" "${run_tag}" "${ckpt_tag}"
  else
    printf '%s/scaledrive/%s/eval/%s' \
      "${exp_root%/}" "${agent_tag}" "${ckpt_tag}"
  fi
}

# Paths: edit these defaults or override them through environment variables.
CODE_ROOT="${CODE_ROOT:-${NAVSIM_DEVKIT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CODE_ROOT="$(cd -- "$CODE_ROOT" && pwd)" || exit 1
PY="$(command -v "${PY:-python3}")" || { echo 'Python not found; activate the environment or set PY.' >&2; exit 1; }
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/vjepa2:${PYTHONPATH:-}"
DATA_ROOT="${DATA_ROOT:-/path/to/data}"
EXP_ROOT="${EXP_ROOT:-${NAVSIM_EXP_ROOT:-/path/to/experiments}}"
MAPS_ROOT="${MAPS_ROOT:-${NUPLAN_MAPS_ROOT:-/path/to/maps}}"
METRIC_CACHE_ROOT="${METRIC_CACHE_ROOT:-${NAVSIM_METRIC_CACHE_ROOT:-/path/to/metric_cache}}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DATA_ROOT}/openscene-v1.1}"
export NAVSIM_DEVKIT_ROOT="$CODE_ROOT"
export NAVSIM_EXP_ROOT="$EXP_ROOT"
export NAVSIM_METRIC_CACHE_ROOT="$METRIC_CACHE_ROOT"
export NUPLAN_MAPS_ROOT="$MAPS_ROOT"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
FEATURE_CACHE_PATH="${FEATURE_CACHE_PATH:-/path/to/feature_cache/navtrain}"
export VJEPA_CKPT="${VJEPA_CKPT:-/path/to/vjepa/latest.pt}"
NAVTEST_METRIC_CACHE="${NAVTEST_METRIC_CACHE:-${METRIC_CACHE_ROOT}/navtest_metric_cache}"

# -------------------- Evaluation configuration --------------------
AGENT="${AGENT:-scaledrive}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
DATA_SPLIT="${DATA_SPLIT:-test}"
PDM_HYDRA_CONFIG_NAME="${PDM_HYDRA_CONFIG_NAME:-default_run_pdm_score_gpu}"
EVAL_EXPERIMENT_NAME="${EVAL_EXPERIMENT_NAME:-${AGENT}_eval}"
TRAIN_RUN_SUBDIR="${TRAIN_RUN_SUBDIR:-}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-1}"
PDM_SCORE_THREADS="${PDM_SCORE_THREADS:-8}"

[[ -n "${CHECKPOINT_PATH}" ]] || die "Set CHECKPOINT_PATH to the policy checkpoint to evaluate"
[[ "${CHECKPOINT_PATH}" == /* ]] || die "CHECKPOINT_PATH must be an absolute path: ${CHECKPOINT_PATH}"

export HYDRA_FULL_ERROR=1
export NAVSIM_DEVKIT_ROOT="${CODE_ROOT}"
export NAVSIM_EXP_ROOT="${EXP_ROOT}"
export NAVSIM_METRIC_CACHE_ROOT="${METRIC_CACHE_ROOT}"
export OPENSCENE_DATA_ROOT
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="${MAPS_ROOT}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/vjepa2:${PYTHONPATH:-}"

log "===== Environment ====="
"${PY}" -V
"${PY}" - <<'PYEOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
PYEOF
df -h /dev/shm || true

log "===== Path checks ====="
required_paths=(
  "${PY}"
  "${CODE_ROOT}"
  "${CODE_ROOT}/navsim/planning/script/run_pdm_score_multi_gpu.py"
  "${MAPS_ROOT}"
  "${VJEPA_CKPT}"
  "${CHECKPOINT_PATH}"
  "${NAVTEST_METRIC_CACHE}/metadata"
  "${METRIC_CACHE_ROOT}/navtrain_metric_cache/metadata"
  "${OPENSCENE_DATA_ROOT}/navsim_logs/${DATA_SPLIT}"
  "${OPENSCENE_DATA_ROOT}/sensor_blobs/${DATA_SPLIT}"
)
for path in "${required_paths[@]}"; do
  [[ -e "${path}" ]] || die "Missing: ${path}"
done

mkdir -p "${EXP_ROOT}"
write_test="${EXP_ROOT}/.eval_writetest.$$"
touch "${write_test}" || die "EXP_ROOT is not writable: ${EXP_ROOT}"
rm -f "${write_test}"

# -------------------- Lightning multi-GPU / multi-node execution --------------------
NNODES="${NNODES:-1}"
NODE_RANK_VALUE="${NODE_RANK:-0}"
case "${NNODES}" in
  ''|*[!0-9]*) die "Invalid node count: ${NNODES}" ;;
esac
case "${NODE_RANK_VALUE}" in
  ''|*[!0-9]*) die "Invalid node rank: ${NODE_RANK_VALUE}" ;;
esac
[[ "${NNODES}" -gt 0 ]] || die "Node count must be greater than zero"

LOCAL_GPU_COUNT="$("${PY}" -c 'import torch; print(torch.cuda.device_count())')"
case "${LOCAL_GPU_COUNT}" in
  ''|*[!0-9]*) die "Invalid GPU count: ${LOCAL_GPU_COUNT}" ;;
esac
[[ "${LOCAL_GPU_COUNT}" -gt 0 ]] || die "No visible GPUs detected"
TOTAL_GPU_COUNT=$((LOCAL_GPU_COUNT * NNODES))

if [[ "${NNODES}" -gt 1 ]]; then
  [[ -n "${MASTER_ADDR:-}" ]] || die "Multi-node evaluation requires MASTER_ADDR"
  export MASTER_ADDR
else
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
export MASTER_PORT="${MASTER_PORT:-29500}"
export NODE_RANK="${NODE_RANK_VALUE}"

log "Distributed: nnodes=${NNODES} node_rank=${NODE_RANK_VALUE} local_gpus=${LOCAL_GPU_COUNT} total_gpus=${TOTAL_GPU_COUNT}"

ckpt_hydra="$(hydra_escape_ckpt_path "${CHECKPOINT_PATH}")"
if [[ -z "${PDM_EVAL_OUTPUT_DIR:-}" ]]; then
  PDM_EVAL_OUTPUT_DIR="$(default_eval_output_dir \
    "${EXP_ROOT}" "${AGENT}" "${TRAIN_RUN_SUBDIR}" "${CHECKPOINT_PATH}")"
fi
mkdir -p "${PDM_EVAL_OUTPUT_DIR}"
export SUBSCORE_PATH="${SUBSCORE_PATH:-${PDM_EVAL_OUTPUT_DIR}}"

eval_cmd=(
  "${PY}"
  "${CODE_ROOT}/navsim/planning/script/run_pdm_score_multi_gpu.py"
  "--config-name=${PDM_HYDRA_CONFIG_NAME}"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "train_test_split.data_split=${DATA_SPLIT}"
  "metric_cache_path=${NAVTEST_METRIC_CACHE}"
  "agent=${AGENT}"
  "agent.checkpoint_path=${ckpt_hydra}"
  "agent.config.wm_backbone.checkpoint_path=${VJEPA_CKPT}"
  "agent.num_gpus=${TOTAL_GPU_COUNT}"
  "experiment_name=${EVAL_EXPERIMENT_NAME}"
  "output_dir=${PDM_EVAL_OUTPUT_DIR}"
  "+trainer.params.devices=${LOCAL_GPU_COUNT}"
  "trainer.params.num_nodes=${NNODES}"
  "dataloader.params.batch_size=${BATCH_SIZE}"
  "dataloader.params.num_workers=${NUM_WORKERS}"
  "dataloader.params.prefetch_factor=${PREFETCH_FACTOR}"
  "worker.threads_per_node=${PDM_SCORE_THREADS}"
)

if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  # Legacy space-separated overrides; prefer quoted command-line arguments.
  # shellcheck disable=SC2206
  extra_overrides=( ${EVAL_EXTRA_OVERRIDES} )
  eval_cmd+=( "${extra_overrides[@]}" )
fi

log "AGENT=${AGENT}"
log "checkpoint=${CHECKPOINT_PATH}"
log "V-JEPA checkpoint=${VJEPA_CKPT}"
log "navtrain scorer cache=${METRIC_CACHE_ROOT}/navtrain_metric_cache"
log "navtest metric cache=${NAVTEST_METRIC_CACHE}"
log "Evaluation output directory=${PDM_EVAL_OUTPUT_DIR}"
log "Command:"
printf '%q ' "${eval_cmd[@]}" "$@"
printf '\n'

cd "${CODE_ROOT}"
"${eval_cmd[@]}" "$@"
