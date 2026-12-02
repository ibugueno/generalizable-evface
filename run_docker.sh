#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-ignacio_event_facial_analysis}"
CONTAINER_NAME="${CONTAINER_NAME:-ignacio_event_facial_analysis}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# DGX host layout. Every path can still be overridden for another server.
REPO_DIR="${FACIAL_ANALYSIS_REPO_DIR:-/home/ignacio.bugueno/cachefs/event-facial-analysis}"
RAW_DATA_DIR="${FACIAL_ANALYSIS_RAW_DATA_DIR:-/home/ignacio.bugueno/cachefs/datasets/raw_data/facial-analysis}"
PROCESSED_DATA_DIR="${FACIAL_ANALYSIS_PROCESSED_DATA_DIR:-/home/ignacio.bugueno/cachefs/datasets/processed_data/facial-analysis}"
OUTPUT_DIR="${FACIAL_ANALYSIS_OUTPUT_DIR:-/home/ignacio.bugueno/cachefs/event-facial-analysis/output}"
FACEPTOR_DIR="${FACIAL_ANALYSIS_FACEPTOR_DIR:-${OUTPUT_DIR}/faceptor}"
FACEPTOR_CONFIG="${FACEPTOR_CONFIG:-/app/faceptor/faceptor_dir/faceptor_project/expreiments/faceptor/stage_1/train_recog_age_biattr_affect_parsing_align.yaml}"

for required_dir in "${REPO_DIR}" "${RAW_DATA_DIR}" "${PROCESSED_DATA_DIR}"; do
    if [[ ! -d "${required_dir}" ]]; then
        echo "Required host directory does not exist: ${required_dir}" >&2
        exit 1
    fi
done
mkdir -p "${OUTPUT_DIR}"
if [[ ! -d "${FACEPTOR_DIR}" ]]; then
    echo "Faceptor directory does not exist: ${FACEPTOR_DIR}" >&2
    echo "Set FACIAL_ANALYSIS_FACEPTOR_DIR to the cloned Faceptor directory and weights." >&2
    exit 1
fi

docker rm -fv "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -it \
    --gpus '"device=0"' \
    --name "${CONTAINER_NAME}" \
    --shm-size="${SHM_SIZE:-224g}" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e FACEPTOR_CONFIG="${FACEPTOR_CONFIG}" \
    -e PYTHONPATH=/app/facial-analysis:/app/faceptor/faceptor_project \
    -e FACIAL_ANALYSIS_RAW_DATA=/app/datasets/raw_data/facial-analysis \
    -e FACIAL_ANALYSIS_PROCESSED_DATA=/app/datasets/processed_data/facial-analysis \
    -e FACIAL_ANALYSIS_OUTPUT=/app/output \
    -v "${REPO_DIR}:/app/facial-analysis" \
    -v "${RAW_DATA_DIR}:/app/datasets/raw_data/facial-analysis" \
    -v "${PROCESSED_DATA_DIR}:/app/datasets/processed_data/facial-analysis" \
    -v "${OUTPUT_DIR}:/app/output" \
    -v "${OUTPUT_DIR}:/app/persistent" \
    -v "${FACEPTOR_DIR}:/app/faceptor:ro" \
    "${IMAGE_NAME}" bash
