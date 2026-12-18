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
NAVTEST_METRIC_CACHE="${NAVTEST_METRIC_CACHE:-${METRIC_CACHE_ROOT}/navtest_metric_cache}"
cd "$CODE_ROOT"
"$PY" navsim/planning/script/run_metric_caching.py \
    "train_test_split=${TRAIN_TEST_SPLIT:-navtest}" \
    "cache.cache_path=${CACHE_PATH:-${NAVTEST_METRIC_CACHE}}" "$@"
