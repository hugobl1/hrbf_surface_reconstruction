#!/usr/bin/env bash
set -euo pipefail

# Extract and evaluate existing BMVS runs with the historical three-stage
# protocol: mask/frustum cleaning, benchmark transform, then Chamfer distance.
# Examples:
#   SCANS="bear cow" ./scripts/evaluation/evaluate_bmvs_runs.sh
#   DATASET_PATH=/data/bmvs OUTPUT_ROOT=output/bmvs ./scripts/evaluation/evaluate_bmvs_runs.sh
#   DRY_RUN=1 SCANS=cow ./scripts/evaluation/evaluate_bmvs_runs.sh

SCANS=${SCANS:-"basketball bear bread camera clock cow dog doll dragon durian fountain gundam house jade man monster sculpture stone"}
DATASET_PATH=${DATASET_PATH:-"./dataset/bmvs"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"output/bmvs"}
ITER=${ITER:-15000}
NUM_VOXELS=${NUM_VOXELS:-1024}
BOUNDING_SPHERE=${BOUNDING_SPHERE:-1.0}
CHAMFER_SEED=${CHAMFER_SEED:-0}
RANDOMIZE_CHAMFER=${RANDOMIZE_CHAMFER:-0}
PYTHON=${PYTHON:-"python"}
DRY_RUN=${DRY_RUN:-0}
read -r -a PYTHON_CMD <<< "${PYTHON}"

run_command() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        printf 'DRY_RUN:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

OUTPUT_ROOT=${OUTPUT_ROOT%/}

chamfer_args=(--seed "${CHAMFER_SEED}")
if [[ "${RANDOMIZE_CHAMFER}" == "1" ]]; then
    chamfer_args=(--randomize)
fi

for scan in ${SCANS}; do
    run_dir="${OUTPUT_ROOT}/${scan}"
    chamfer_file="${run_dir}/chamfer.txt"

    if [[ "${DRY_RUN}" != "1" ]]; then
        if [[ ! -d "${run_dir}" ]]; then
            echo "Run directory not found: ${run_dir}" >&2
            exit 1
        fi
        if [[ ! -d "${DATASET_PATH}/${scan}" ]]; then
            echo "BMVS scene not found: ${DATASET_PATH}/${scan}" >&2
            exit 1
        fi
    fi

    echo "=== BMVS ${scan}: extracting mesh at iteration ${ITER} ==="
    run_command "${PYTHON_CMD[@]}" main_extract_mesh.py \
        -output "${run_dir}" \
        -iter "${ITER}" \
        -num_voxels "${NUM_VOXELS}" \
        --crop

    if [[ "${DRY_RUN}" == "1" ]]; then
        mesh_name="mesh_50_${ITER}.ply"
    else
        preferred_mesh="${run_dir}/meshes/mesh_50_${ITER}.ply"
        if [[ -f "${preferred_mesh}" ]]; then
            mesh_name=${preferred_mesh##*/}
        else
            mesh_name=$(find "${run_dir}/meshes" -maxdepth 1 -name "mesh_*.ply" -printf "%T@ %f\n" | sort -n | tail -1 | cut -d' ' -f2-)
            if [[ -z "${mesh_name}" ]]; then
                echo "No mesh_*.ply found in ${run_dir}/meshes" >&2
                exit 1
            fi
        fi
    fi

    echo "=== BMVS ${scan}: cleaning, transforming, and evaluating ${mesh_name} ==="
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
        printf 'Mesh name: new_%s_scaled.ply\nScan name: %s\n' \
            "${scan}" "${scan}" >> "${chamfer_file}"
    fi
done
