#!/usr/bin/env bash
set -euo pipefail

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

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

AGENT="${AGENT:-scaledrive}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
DATA_SPLIT="${DATA_SPLIT:-trainval}"
CACHE_PATH="${CACHE_PATH:-${FEATURE_CACHE_PATH}}"
# Use sequential workers to limit memory usage. For Ray: WORKER=ray_distributed_no_torch THREADS_PER_NODE=2
WORKER="${WORKER:-sequential}"
THREADS_PER_NODE="${THREADS_PER_NODE:-2}"
# Reuse existing cache entries unless forced to recompute.
FORCE_CACHE_COMPUTATION="${FORCE_CACHE_COMPUTATION:-false}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"

export HYDRA_FULL_ERROR=1
MAP_STAGE_LOCAL="${MAP_STAGE_LOCAL:-1}"
MAP_LOCAL_ROOT="${MAP_LOCAL_ROOT:-/tmp/${USER:-user}/openscene_maps}"
export OGR_SQLITE_PRAGMA="${OGR_SQLITE_PRAGMA:-immutable=1}"

if [[ "${MAP_STAGE_LOCAL}" == "1" || "${MAP_STAGE_LOCAL,,}" == "true" ]]; then
  log "staging maps: ${NUPLAN_MAPS_ROOT} -> ${MAP_LOCAL_ROOT}"
  mkdir -p "${MAP_LOCAL_ROOT}"
  if [[ ! -f "${MAP_LOCAL_ROOT}/.stage_ok" ]]; then
    if command -v rsync >/dev/null 2>&1; then
      rsync -aH "${NUPLAN_MAPS_ROOT}/" "${MAP_LOCAL_ROOT}/"
    else
      cp -a "${NUPLAN_MAPS_ROOT}/." "${MAP_LOCAL_ROOT}/"
    fi
    touch "${MAP_LOCAL_ROOT}/.stage_ok"
  else
    log "reuse local maps: ${MAP_LOCAL_ROOT}"
  fi
  export NUPLAN_MAPS_ROOT="${MAP_LOCAL_ROOT}"
fi

mkdir -p "${CACHE_PATH}"

log "AGENT=${AGENT}"
log "TRAIN_TEST_SPLIT=${TRAIN_TEST_SPLIT}"
log "DATA_SPLIT=${DATA_SPLIT}"
log "CACHE_PATH=${CACHE_PATH}"
log "WORKER=${WORKER} THREADS_PER_NODE=${THREADS_PER_NODE}"
log "FORCE_CACHE_COMPUTATION=${FORCE_CACHE_COMPUTATION}"
log "NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT}"
log "OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT}"
log "NAVSIM_METRIC_CACHE_ROOT=${NAVSIM_METRIC_CACHE_ROOT}"

if [[ -z "${NAVSIM_METRIC_CACHE_ROOT}" ]]; then
  log "ERROR: NAVSIM_METRIC_CACHE_ROOT is empty"
  exit 1
fi
if [[ ! -d "${NAVSIM_METRIC_CACHE_ROOT}/navtrain_metric_cache/metadata" ]]; then
  log "ERROR: missing ${NAVSIM_METRIC_CACHE_ROOT}/navtrain_metric_cache/metadata"
  log "Run scripts/cache/cache_train_metrics.sh first, or set METRIC_CACHE_ROOT to an existing cache root."
  ls "${NAVSIM_METRIC_CACHE_ROOT}" 2>/dev/null || true
  exit 1
fi
if [[ ! -d "${OPENSCENE_DATA_ROOT}/navsim_logs/${DATA_SPLIT}" ]]; then
  log "ERROR: missing ${OPENSCENE_DATA_ROOT}/navsim_logs/${DATA_SPLIT}"
  log "available splits:"
  ls "${OPENSCENE_DATA_ROOT}/navsim_logs" || true
  exit 1
fi
if [[ ! -d "${OPENSCENE_DATA_ROOT}/sensor_blobs/${DATA_SPLIT}" ]]; then
  log "ERROR: missing ${OPENSCENE_DATA_ROOT}/sensor_blobs/${DATA_SPLIT}"
  log "available sensor_blobs:"
  ls "${OPENSCENE_DATA_ROOT}/sensor_blobs" || true
  exit 1
fi
if [[ -z "$(ls -A "${OPENSCENE_DATA_ROOT}/navsim_logs/${DATA_SPLIT}" 2>/dev/null)" ]]; then
log "ERROR: ${OPENSCENE_DATA_ROOT}/navsim_logs/${DATA_SPLIT} is an empty directory"
exit 1
fi
if [[ -z "$(ls -A "${OPENSCENE_DATA_ROOT}/sensor_blobs/${DATA_SPLIT}" 2>/dev/null)" ]]; then
log "ERROR: ${OPENSCENE_DATA_ROOT}/sensor_blobs/${DATA_SPLIT} is an empty directory"
exit 1
fi

hydra_args=(
  "agent=${AGENT}"
  "agent.config.wm_backbone.checkpoint_path=${VJEPA_CKPT}"
  "experiment_name=cache_${TRAIN_TEST_SPLIT}_${AGENT}"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "train_test_split.data_split=${DATA_SPLIT}"
  "cache_path=${CACHE_PATH}"
  "force_cache_computation=${FORCE_CACHE_COMPUTATION}"
  "worker=${WORKER}"
)

if [[ "${WORKER}" == "ray_distributed_no_torch" || "${WORKER}" == "ray_distributed" ]]; then
  hydra_args+=( "worker.threads_per_node=${THREADS_PER_NODE}" )
fi

if [[ -n "${EXTRA_OVERRIDES}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_OVERRIDES} )
  hydra_args+=( "${extra[@]}" )
fi

cd "${NAVSIM_DEVKIT_ROOT}"
log "python args: ${hydra_args[*]}"
"$PY" navsim/planning/script/run_dataset_caching.py "${hydra_args[@]}" "$@"

log "verify:"
du -sh "${CACHE_PATH}"
echo -n "feature gz: "; find "${CACHE_PATH}" -name "scaledrive_feature.gz" | wc -l
echo -n "target gz:  "; find "${CACHE_PATH}" -name "scaledrive_target.gz" | wc -l
log "DONE"
