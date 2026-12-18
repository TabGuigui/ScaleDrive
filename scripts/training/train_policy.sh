#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${CODE_ROOT:-${NAVSIM_DEVKIT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}"
CODE_ROOT="$(cd -- "$CODE_ROOT" && pwd)"
PY="$(command -v "${PY:-python3}")"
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
export VJEPA_CKPT="${VJEPA_CKPT:-/path/to/vjepa/latest.pt}"

AGENT="${AGENT:-scaledrive}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-$AGENT}"
SPLIT="${SPLIT:-navtrain}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TRAIN_ON_TRAINVAL="${TRAIN_ON_TRAINVAL:-false}"
AUTO_RESUME="${AUTO_RESUME:-false}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-1}"
FEATURE_CACHE_PATH="${FEATURE_CACHE_PATH:-/path/to/feature_cache/navtrain}"

NNODES="${NNODES:-1}"
LOCAL_GPU_COUNT="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
TOTAL_GPU_COUNT=$((LOCAL_GPU_COUNT * NNODES))
if (( NNODES > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR for multi-node training}"
else
    export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
export MASTER_PORT="${MASTER_PORT:-29500}"
export NODE_RANK="${NODE_RANK:-0}"

cd "$CODE_ROOT"
exec "$PY" navsim/planning/script/run_training.py \
    --config-name=default_training \
    "agent=${AGENT}" \
    "agent.num_gpus=${TOTAL_GPU_COUNT}" \
    "agent.config.wm_backbone.checkpoint_path=${VJEPA_CKPT}" \
    "experiment_name=${EXPERIMENT_NAME}" \
    "train_test_split=${SPLIT}" \
    "cache_path=${FEATURE_CACHE_PATH}" \
    use_cache_without_dataset=true \
    "train_on_trainval=${TRAIN_ON_TRAINVAL}" \
    "auto_resume=${AUTO_RESUME}" \
    "trainer.params.max_epochs=${MAX_EPOCHS}" \
    "trainer.params.num_nodes=${NNODES}" \
    "+trainer.params.devices=${LOCAL_GPU_COUNT}" \
    validation_run=false \
    trainer.params.check_val_every_n_epoch=10 \
    trainer.params.limit_val_batches=1.0 \
    trainer.params.num_sanity_val_steps=0 \
    "dataloader.params.batch_size=${BATCH_SIZE}" \
    "dataloader.params.num_workers=${NUM_WORKERS}" \
    "dataloader.params.prefetch_factor=${PREFETCH_FACTOR}" \
    seed=2 \
    "$@"
