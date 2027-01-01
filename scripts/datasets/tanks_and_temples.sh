#!/usr/bin/env bash
set -euo pipefail

# Tanks and Temples train/extract/F-score runner.
# Examples:
#   SCENES="Ignatius Truck" ./scripts/datasets/tanks_and_temples.sh
#   DRY_RUN=1 SCENES="Ignatius" ./scripts/datasets/tanks_and_temples.sh

PROTOCOL=${PROTOCOL:-dense}
SCENES=${SCENES:-"Barn Caterpillar Courthouse Ignatius Meetingroom Truck"}
DATASET_PATH=${DATASET_PATH:-"./dataset/tanks_and_temples/tnt"}
CONFIG=${CONFIG:-"configs/tanks_and_temples.yml"}
N_ITERS=${N_ITERS:-30000}
NUM_VOXELS=${NUM_VOXELS:-1024}
RESOLUTION_RADIUS=${RESOLUTION_RADIUS:-2.0}
PLY_NAME=${PLY_NAME:-"sparse/0/points3D.ply"}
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

if [[ "${PROTOCOL}" != pgsr && "${PROTOCOL}" != dense ]]; then
    echo "Expected PROTOCOL=pgsr or PROTOCOL=dense" >&2
    exit 1
fi

for scene in ${SCENES}; do
    scene_path="${DATASET_PATH}/${scene}"
    run_name="tnt_${scene}"
    ply_name="${PLY_NAME}"
    extract_args=(-num_voxels "${NUM_VOXELS}" --crop)
    if [[ "${PROTOCOL}" == dense ]]; then
        run_name="tnt_dense_${scene}"
        ply_name="${scene}_COLMAP_phase3_2m_full.ply"
        case "${scene}" in
            Barn)        voxels=2016 ;;
            Caterpillar) voxels=1728 ;;
            Courthouse)  voxels=2080 ;;
            Ignatius)    voxels=1024 ;;
            Meetingroom) voxels=2048 ;;
            Truck)       voxels=2208 ;;
            *) echo "No extraction grid for ${scene}" >&2; exit 1 ;;
        esac
        extract_args=(-num_voxels "${voxels}" --block_voxels 256 --tandt)
    fi
    run_dir="output/${run_name}"
    trajectory="${scene_path}/${scene}_COLMAP_SfM.log"

    if [[ "${DRY_RUN}" != "1" ]]; then
        required_paths=(
            "${scene_path}"
            "${scene_path}/${ply_name}"
            "${trajectory}"
            "${scene_path}/${scene}.ply"
            "${scene_path}/${scene}.json"
            "${scene_path}/${scene}_mapping_reference.txt"
            "${scene_path}/${scene}_trans.txt"
        )
        if [[ "${PROTOCOL}" == dense ]]; then
            required_paths+=("${scene_path}/transforms.json")
        fi
        for required_path in "${required_paths[@]}"; do
            if [[ ! -e "${required_path}" ]]; then
                echo "Required Tanks and Temples input not found: ${required_path}" >&2
                exit 1
            fi
        done
    fi

    echo "=== Tanks and Temples ${scene}: training ==="
    run_command "${PYTHON_CMD[@]}" main_train.py \
        -config "${CONFIG}" \
        --save_dir "${run_name}" \
        --arg_names \
            scene.source_path \
            scene.train_resolution_radii \
            scene.test_resolution_radii \
            pointcloud.ply.ply_name \
            training.n_iters \
        --arg_values \
            "${scene_path}" \
            "[${RESOLUTION_RADIUS}]" \
            "[${RESOLUTION_RADIUS}]" \
            "${ply_name}" \
            "${N_ITERS}"

    echo "=== Tanks and Temples ${scene}: extracting mesh ==="
    run_command "${PYTHON_CMD[@]}" main_extract_mesh.py \
        -output "${run_dir}" \
        -iter "${N_ITERS}" \
        "${extract_args[@]}"

    mesh_path="${run_dir}/meshes/mesh_50_${N_ITERS}.ply"
    if [[ "${DRY_RUN}" != "1" && ! -f "${mesh_path}" ]]; then
        echo "Expected mesh not found: ${mesh_path}" >&2
        exit 1
    fi
    if [[ "${PROTOCOL}" == dense ]]; then
        visible_mesh="${mesh_path%.ply}_visible.ply"
        run_command "${PYTHON_CMD[@]}" scripts/tnt_postprocess_mesh.py \
            "${mesh_path}" "${visible_mesh}" \
            --mode visible --transforms "${scene_path}/transforms.json"
        mesh_path="${visible_mesh}"
    fi

    echo "=== Tanks and Temples ${scene}: official F-score evaluation ==="
    run_command "${PYTHON_CMD[@]}" scripts/eval_tnt_f1.py \
        --dataset-dir "${scene_path}" \
        --traj-path "${trajectory}" \
        --ply-path "${mesh_path}" \
        --out-dir "${run_dir}/tnt_official_evaluation"
done
