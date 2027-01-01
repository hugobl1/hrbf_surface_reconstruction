#!/usr/bin/env bash
set -euo pipefail

# Full DTU train/extract/eval runner.
# Override defaults with environment variables, for example:
#   PYTHON="conda run -n optix python" SCANS="24 65 105" ./scripts/datasets/dtu.sh
#   DRY_RUN=1 SCANS="24" ./scripts/datasets/dtu.sh

SCANS=${SCANS:-"24 37 40 55 63 65 69 83 97 105 106 110 114 118 122"}
DATASET_PATH=${DATASET_PATH:-"./dataset/dtu"}
DTU_CLEAN_DATASET_PATH=${DTU_CLEAN_DATASET_PATH:-"${DATASET_PATH}"}
DTU_EVAL_DATASET_PATH=${DTU_EVAL_DATASET_PATH:-"${DATASET_PATH}/evaluation"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"output/dtu"}
CONFIG=${CONFIG:-"configs/dtu.yml"}
PYTHON=${PYTHON:-"python"}
DRY_RUN=${DRY_RUN:-0}
read -r -a PYTHON_CMD <<< "${PYTHON}"

N_ITERS=${N_ITERS:-15000}
NUM_VOXELS=${NUM_VOXELS:-512}
CHAMFER_SEED=${CHAMFER_SEED:-0}
RANDOMIZE_CHAMFER=${RANDOMIZE_CHAMFER:-0}

OUTPUT_ROOT=${OUTPUT_ROOT%/}
if [[ "${OUTPUT_ROOT}" == output/* ]]; then
    SAVE_ROOT="${OUTPUT_ROOT#output/}"
else
    SAVE_ROOT="${OUTPUT_ROOT}"
    OUTPUT_ROOT="output/${OUTPUT_ROOT}"
fi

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

if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUTPUT_ROOT}"
fi

chamfer_args=(--seed "${CHAMFER_SEED}")
if [[ "${RANDOMIZE_CHAMFER}" == "1" ]]; then
    chamfer_args=(--randomize)
fi

for scan in ${SCANS}; do
    scene_path="${DATASET_PATH}/dtu_scan${scan}"
    run_name="dtu_scan${scan}"
    run_dir="${OUTPUT_ROOT}/${run_name}"
    chamfer_file="${run_dir}/chamfer.txt"

    echo "=== DTU scan ${scan}: training ==="
    run_command "${PYTHON_CMD[@]}" main_train.py \
        -config "${CONFIG}" \
        --save_dir "${SAVE_ROOT}/${run_name}" \
        --arg_names scene.source_path training.n_iters \
        --arg_values "${scene_path}" "${N_ITERS}"

    echo "=== DTU scan ${scan}: extracting mesh ==="
    run_command "${PYTHON_CMD[@]}" main_extract_mesh.py \
        -output "${run_dir}" \
        -iter "${N_ITERS}" \
        -num_voxels "${NUM_VOXELS}" \
        --crop

    if [[ "${DRY_RUN}" == "1" ]]; then
        mesh_name="mesh_<generated>.ply"
    else
        mesh_name=$(find "${run_dir}/meshes" -maxdepth 1 -name "mesh_*.ply" -printf "%T@ %f\n" | sort -n | tail -1 | cut -d' ' -f2-)
        if [ -z "${mesh_name}" ]; then
            echo "No mesh_*.ply found in ${run_dir}/meshes" >&2
            exit 1
        fi
    fi

    echo "=== DTU scan ${scan}: cleaning mesh ${mesh_name} ==="
    run_command "${PYTHON_CMD[@]}" misc/clean_mesh.py \
        --base_dir "${OUTPUT_ROOT}" \
        --mesh_name "${mesh_name}" \
        --scan "${scan}" \
        --dataset_dir "${DTU_CLEAN_DATASET_PATH}"

    echo "=== DTU scan ${scan}: evaluating Chamfer ==="
    run_command "${PYTHON_CMD[@]}" misc/dtu_eval.py \
        --base_dir "${OUTPUT_ROOT}" \
        --scan "${scan}" \
        --mesh_name "new_${scan}.ply" \
        --dataset_dir "${DTU_EVAL_DATASET_PATH}" \
        --save_file "${chamfer_file}" \
        "${chamfer_args[@]}"
done
