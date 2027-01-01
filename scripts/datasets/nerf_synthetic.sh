#!/usr/bin/env bash
set -euo pipefail

# Unified NeRF Synthetic train/render/extract runner.
# Examples:
#   SCENES="hotdog chair" ./scripts/datasets/nerf_synthetic.sh
#   SCENES="lego" N_ITERS=15000 ./scripts/datasets/nerf_synthetic.sh
#   DRY_RUN=1 SCENES="ficus" ./scripts/datasets/nerf_synthetic.sh

SCENES=${SCENES:-"chair drums ficus hotdog lego materials mic ship"}
DATASET_PATH=${DATASET_PATH:-"./dataset/nerf_synthetic"}
CONFIG=${CONFIG:-"configs/nerf_synthetic.yml"}
N_ITERS=${N_ITERS:-30000}
NUM_VOXELS=${NUM_VOXELS:-1024}
PLY_NAME=${PLY_NAME:-"fused_light.ply"}
PYTHON=${PYTHON:-"python"}
DRY_RUN=${DRY_RUN:-0}
read -r -a PYTHON_CMD <<< "${PYTHON}"

run_command() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        for argument in "$@"; do
            if [[ "${argument}" == "main_train.py" ]]; then
                "$@" --dry-run >/dev/null
                printf 'VALIDATED:'
                printf ' %q' "$@"
                printf '\n'
                return
            fi
        done
        printf 'DRY_RUN:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ ! -f "${CONFIG}" ]]; then
    echo "Configuration not found: ${CONFIG}" >&2
    exit 1
fi

for scene in ${SCENES}; do
    scene_path="${DATASET_PATH}/${scene}"
    if [[ "${DRY_RUN}" != "1" ]]; then
        if [[ ! -d "${scene_path}" ]]; then
            echo "Scene directory not found: ${scene_path}" >&2
            exit 1
        fi
        if [[ ! -f "${scene_path}/${PLY_NAME}" ]]; then
            echo "Point cloud not found: ${scene_path}/${PLY_NAME}" >&2
            exit 1
        fi
    fi

    echo "=== NeRF Synthetic ${scene}: training ==="
    run_command "${PYTHON_CMD[@]}" main_train.py \
        -config "${CONFIG}" \
        --save_dir "${scene}" \
        --arg_names \
            scene.source_path \
            pointcloud.ply.ply_name \
            training.n_iters \
        --arg_values \
            "${scene_path}" \
            "${PLY_NAME}" \
            "${N_ITERS}"

    echo "=== NeRF Synthetic ${scene}: evaluation ==="
    run_command "${PYTHON_CMD[@]}" main_test.py \
        -output "output/${scene}" \
        -iter "${N_ITERS}"

    echo "=== NeRF Synthetic ${scene}: extracting mesh ==="
    run_command "${PYTHON_CMD[@]}" main_extract_mesh.py \
        -output "output/${scene}" \
        -iter "${N_ITERS}" \
        -num_voxels "${NUM_VOXELS}" \
        --crop
done
