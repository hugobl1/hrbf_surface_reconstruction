#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_name=${HERMITE_ENV_NAME:-hermite_reconstruction}
env_file="${repo_dir}/environment.yml"
requirements_file="${repo_dir}/requirements.txt"

if [[ -n "${CONDA_EXE:-}" ]]; then
    conda_exe=${CONDA_EXE}
elif command -v mamba >/dev/null 2>&1; then
    conda_exe=$(command -v mamba)
elif command -v conda >/dev/null 2>&1; then
    conda_exe=$(command -v conda)
else
    echo "Conda or Mamba was not found. Install Miniforge and set CONDA_EXE if needed." >&2
    exit 2
fi

if [[ -n "${HERMITE_ENV_PREFIX:-}" ]]; then
    env_prefix=${HERMITE_ENV_PREFIX}
    env_selector=(--prefix "${env_prefix}")
    activation_target=${env_prefix}
else
    env_selector=(--name "${env_name}")
    activation_target=${env_name}
    env_prefix=$("${conda_exe}" env list | awk -v name="${env_name}" '$1 == name {print $NF; exit}')
fi

if [[ -z "${OPTIX_PATH:-}" || ! -f "${OPTIX_PATH}/include/optix.h" ]]; then
    echo "OPTIX_PATH must point to NVIDIA OptiX SDK 7.6 (include/optix.h is required)." >&2
    exit 3
fi

if [[ -n "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    torch_arch=${TORCH_CUDA_ARCH_LIST}
elif ! torch_arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n '1p') || [[ -z "${torch_arch}" ]]; then
    echo "Cannot detect the GPU compute capability. Set TORCH_CUDA_ARCH_LIST (for example 8.9)." >&2
    exit 4
fi
if [[ ! "${torch_arch}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "Invalid TORCH_CUDA_ARCH_LIST=${torch_arch}; expected one capability such as 8.9." >&2
    exit 4
fi
tcnn_arch=${torch_arch/./}

if [[ -n "${env_prefix:-}" && -x "${env_prefix}/bin/python" ]]; then
    echo "Updating reference environment: ${activation_target} (${env_prefix})"
    CONDA_CHANNEL_PRIORITY=strict \
        "${conda_exe}" env update "${env_selector[@]}" --file "${env_file}" --prune
else
    echo "Creating reference environment: ${activation_target}"
    CONDA_CHANNEL_PRIORITY=strict \
        "${conda_exe}" env create "${env_selector[@]}" --file "${env_file}"
    if [[ -z "${HERMITE_ENV_PREFIX:-}" ]]; then
        env_prefix=$("${conda_exe}" env list | awk -v name="${env_name}" '$1 == name {print $NF; exit}')
    fi
fi

if [[ -z "${env_prefix:-}" || ! -x "${env_prefix}/bin/python" ]]; then
    echo "Could not resolve the installed environment prefix for ${activation_target}." >&2
    exit 5
fi

env_python="${env_prefix}/bin/python"
env_bin="${env_prefix}/bin"
host_cc="${env_bin}/x86_64-conda-linux-gnu-cc"
host_cxx="${env_bin}/x86_64-conda-linux-gnu-c++"

if [[ -f "${env_prefix}/targets/x86_64-linux/include/vector_functions.h" ]]; then
    cuda_include="${env_prefix}/targets/x86_64-linux/include"
elif [[ -f "${env_prefix}/include/vector_functions.h" ]]; then
    cuda_include="${env_prefix}/include"
else
    echo "CUDA headers are incomplete: vector_functions.h is missing from ${env_prefix}." >&2
    exit 5
fi
if [[ -d "${env_prefix}/targets/x86_64-linux/lib" ]]; then
    cuda_lib="${env_prefix}/targets/x86_64-linux/lib"
else
    cuda_lib="${env_prefix}/lib"
fi

echo "Installing PyTorch 2.5.0 / CUDA 12.4 wheels..."
"${env_python}" -m pip install --upgrade \
    torch==2.5.0 torchvision==0.20.0 \
    --index-url https://download.pytorch.org/whl/cu124

echo "Installing Python runtime, evaluation and GUI dependencies..."
"${env_python}" -m pip install --requirement "${requirements_file}"

echo "Building simple-knn for compute capability ${torch_arch}..."
(cd "${repo_dir}/submodules/simple-knn" && \
    PATH="${env_bin}:/usr/bin:/bin" \
    CUDA_HOME="${env_prefix}" \
    CC="${host_cc}" \
    CXX="${host_cxx}" \
    "${env_python}" setup.py clean --all)
PATH="${env_bin}:/usr/bin:/bin" \
CUDA_HOME="${env_prefix}" \
CPATH="${cuda_include}:${OPTIX_PATH}/include" \
LIBRARY_PATH="${cuda_lib}" \
CC="${host_cc}" \
CXX="${host_cxx}" \
NVCC_CCBIN="${host_cc}" \
TORCH_CUDA_ARCH_LIST="${torch_arch}" \
    "${env_python}" -m pip install --no-build-isolation --no-deps --force-reinstall \
    "${repo_dir}/submodules/simple-knn"

echo "Building Python-OptiX 1.0.0 against OptiX SDK 7.6..."
PATH="${env_bin}:/usr/bin:/bin" \
CUDA_HOME="${env_prefix}" \
CPATH="${cuda_include}:${OPTIX_PATH}/include" \
LIBRARY_PATH="${cuda_lib}" \
CC="${host_cc}" \
CXX="${host_cxx}" \
NVCC_CCBIN="${host_cc}" \
OPTIX_PATH="${OPTIX_PATH}" \
OPTIX_EMBED_HEADERS=1 \
    "${env_python}" -m pip install --no-build-isolation --no-deps --force-reinstall \
    python-optix==1.0.0

echo "Building tiny-cuda-nn v2.0 for compute capability ${tcnn_arch}..."
tcnn_dir="${env_prefix}/src/tiny-cuda-nn"
if [[ -d "${tcnn_dir}/.git" ]]; then
    git -C "${tcnn_dir}" fetch --tags --force
    git -C "${tcnn_dir}" checkout --force v2.0
else
    mkdir -p "${env_prefix}/src"
    git clone --branch v2.0 --recursive https://github.com/NVlabs/tiny-cuda-nn.git "${tcnn_dir}"
fi
git -C "${tcnn_dir}" submodule update --init --recursive
PATH="${env_bin}:/usr/bin:/bin" \
CUDA_HOME="${env_prefix}" \
CPATH="${cuda_include}" \
LIBRARY_PATH="${cuda_lib}:${cuda_lib}/stubs" \
CC="${host_cc}" \
CXX="${host_cxx}" \
NVCC_CCBIN="${host_cc}" \
TCNN_CUDA_ARCHITECTURES="${tcnn_arch}" \
MAX_JOBS="${MAX_JOBS:-2}" \
    "${env_python}" -m pip install --no-build-isolation --no-deps --force-reinstall \
    "${tcnn_dir}/bindings/torch"

mkdir -p "${env_prefix}/share/hermite_reconstruction"
"${conda_exe}" list --prefix "${env_prefix}" --explicit > "${env_prefix}/share/hermite_reconstruction/conda-explicit.txt"
"${env_python}" -m pip freeze > "${env_prefix}/share/hermite_reconstruction/pip-freeze.txt"

echo
echo "Reference environment installed successfully."
echo "Activate it with: conda activate ${activation_target}"
echo "Then run: python scripts/check_env.py"
