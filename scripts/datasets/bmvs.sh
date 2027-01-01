#!/usr/bin/env bash
set -euo pipefail

# Unified BMVS train/extract/evaluate runner.
# Examples:
#   SCANS="bear cow" ./scripts/datasets/bmvs.sh
#   NEURAL_BACKGROUND=1 SCANS="bear cow" ./scripts/datasets/bmvs.sh
#   DRY_RUN=1 SCANS="cow" ./scripts/datasets/bmvs.sh

SCANS=${SCANS:-"basketball bear bread camera clock cow dog doll dragon durian fountain gundam house jade man monster sculpture stone"}
DATASET_PATH=${DATASET_PATH:-"./dataset/bmvs"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"output/bmvs"}
RUN_PREFIX=${RUN_PREFIX:-""}
CONFIG=${CONFIG:-"configs/bmvs.yml"}
PYTHON=${PYTHON:-"python"}
DRY_RUN=${DRY_RUN:-0}
read -r -a PYTHON_CMD <<< "${PYTHON}"

N_ITERS=${N_ITERS:-15000}
NUM_VOXELS=${NUM_VOXELS:-1024}
NEURAL_BACKGROUND=${NEURAL_BACKGROUND:-0}
BG_TYPE=${BG_TYPE:-"outside_tcnn"}
BG_LR=${BG_LR:-0.001}
BG_RESOLUTION=${BG_RESOLUTION:-64}
BG_SAMPLES=${BG_SAMPLES:-32}
BG_OUTSIDE_RADIUS=${BG_OUTSIDE_RADIUS:-1.0}
BOUNDING_SPHERE=${BOUNDING_SPHERE:-1.0}
BG_OUTSIDE_DEPTH=${BG_OUTSIDE_DEPTH:-4.0}
ENTROPY=${ENTROPY:-0.0}
CHAMFER_SEED=${CHAMFER_SEED:-0}
RANDOMIZE_CHAMFER=${RANDOMIZE_CHAMFER:-0}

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

OUTPUT_ROOT=${OUTPUT_ROOT%/}
if [[ "${OUTPUT_ROOT}" == output/* ]]; then
    SAVE_ROOT=${OUTPUT_ROOT#output/}
else
    SAVE_ROOT=${OUTPUT_ROOT}
    OUTPUT_ROOT="output/${OUTPUT_ROOT}"
fi

if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUTPUT_ROOT}"
fi

background_args=()
if [[ "${NEURAL_BACKGROUND}" == "1" ]]; then
    background_args=(
        --neural_background
        --neural_background_type "${BG_TYPE}"
        --neural_background_lr "${BG_LR}"
        --neural_background_resolution "${BG_RESOLUTION}"
        --neural_background_n_samples "${BG_SAMPLES}"
        --neural_background_outside_radius "${BG_OUTSIDE_RADIUS}"
        --neural_background_outside_depth "${BG_OUTSIDE_DEPTH}"
        --lambda_entropy_loss "${ENTROPY}"
    )
fi

chamfer_args=(--seed "${CHAMFER_SEED}")
if [[ "${RANDOMIZE_CHAMFER}" == "1" ]]; then
    chamfer_args=(--randomize)
fi

for scan in ${SCANS}; do
    scene_path="${DATASET_PATH}/${scan}"
    run_name=${scan}
    if [[ -n "${RUN_PREFIX}" ]]; then
        run_name="${RUN_PREFIX}_${scan}"
    fi
    run_dir="${OUTPUT_ROOT}/${run_name}"
    chamfer_file="${run_dir}/chamfer.txt"

    if [[ "${DRY_RUN}" != "1" && ! -d "${scene_path}" ]]; then
        echo "Scene directory not found: ${scene_path}" >&2
        exit 1
    fi

    echo "=== BMVS ${scan}: training ==="
    run_command "${PYTHON_CMD[@]}" main_train.py \
        -config "${CONFIG}" \
        --save_dir "${SAVE_ROOT}/${run_name}" \
        --arg_names scene.source_path training.n_iters \
        --arg_values "${scene_path}" "${N_ITERS}" \
        "${background_args[@]}"

    echo "=== BMVS ${scan}: extracting mesh ==="
    run_command "${PYTHON_CMD[@]}" main_extract_mesh.py \
        -output "${run_dir}" \
        -iter "${N_ITERS}" \
        -num_voxels "${NUM_VOXELS}" \
        --crop

    if [[ "${DRY_RUN}" == "1" ]]; then
        mesh_name="mesh_<generated>.ply"
    else
        mesh_name=$(find "${run_dir}/meshes" -maxdepth 1 -name "mesh_*.ply" -printf "%T@ %f\n" | sort -n | tail -1 | cut -d' ' -f2-)
        if [[ -z "${mesh_name}" ]]; then
            echo "No mesh_*.ply found in ${run_dir}/meshes" >&2
            exit 1
        fi
    fi

    echo "=== BMVS ${scan}: evaluating Chamfer ==="
    if [[ "${DRY_RUN}" == "1" ]]; then
        run_command "${PYTHON_CMD[@]}" scripts/eval_bmvs_run_chamfer.py \
            --run_dir "${run_dir}" \
            --dataset-dir "${DATASET_PATH}" \
            --scan "${scan}" \
            --mesh_name "${mesh_name}" \
            --bounding_sphere "${BOUNDING_SPHERE}" \
            "${chamfer_args[@]}"
    else
        run_command "${PYTHON_CMD[@]}" scripts/eval_bmvs_run_chamfer.py \
            --run_dir "${run_dir}" \
            --dataset-dir "${DATASET_PATH}" \
            --scan "${scan}" \
            --mesh_name "${mesh_name}" \
            --bounding_sphere "${BOUNDING_SPHERE}" \
            "${chamfer_args[@]}" | tee "${chamfer_file}"
    fi
done
