# Installation

## Supported reference platform

The maintained installation targets:

- Ubuntu 22.04 LTS on x86-64;
- Python 3.10;
- PyTorch 2.5.0 with CUDA 12.4 wheels;
- NVIDIA CUDA Toolkit 12.4.1;
- NVIDIA OptiX SDK 7.6;
- an NVIDIA GPU with a driver compatible with CUDA 12.4.

The setup has also been exercised successfully on Ubuntu 26.04 with an RTX
4090. Other Linux distributions may work but are not reference platforms.
Windows is currently unvalidated.

## Prerequisites

Install Conda or Mamba and download the NVIDIA OptiX SDK 7.6. The setup only
needs the SDK headers; the NVIDIA driver supplies the OptiX runtime. Confirm
that the following file exists:

```text
/absolute/path/NVIDIA-OptiX-SDK-7.6.0-linux64-x86_64/include/optix.h
```

## Create the environment

From the repository root:

```bash
export OPTIX_PATH=/absolute/path/NVIDIA-OptiX-SDK-7.6.0-linux64-x86_64
bash scripts/setup_env.sh
conda activate hermite_reconstruction
```

The script creates or updates the named Conda environment
`hermite_reconstruction`. It installs the pinned Python dependencies and builds
Simple-KNN, Python-OptiX and tiny-cuda-nn. It detects the first visible GPU
compute capability. On a build machine where detection is unavailable, specify
one capability explicitly:

```bash
TORCH_CUDA_ARCH_LIST=8.9 bash scripts/setup_env.sh
```

Use a single value such as `8.6` or `8.9`; the resulting CUDA extensions
target that architecture. Set `HERMITE_ENV_NAME` to choose another Conda
environment name. Alternatively, set `HERMITE_ENV_PREFIX` to use an isolated
prefix. Re-running the setup updates the same environment.

## Verify the installation

The diagnostic checks all required imports, CUDA headers, PyTorch GPU
arithmetic, CuPy/NVRTC compilation, a tiny-cuda-nn forward pass, Simple-KNN and
OptiX module compilation:

```bash
python scripts/check_env.py
```

For an import-only check on a login node without a GPU (the tiny-cuda-nn
import is deferred because it queries the active CUDA device):

```bash
python scripts/check_env.py --imports-only
```

To additionally require Ubuntu 22.04 exactly, add `--strict-platform`.

## Troubleshooting

### `vector_functions.h` is missing

Do not copy an existing Conda environment between directories: its CUDA header
links may retain absolute paths. Recreate it with `scripts/setup_env.sh`. For a
nonstandard CUDA installation, `HERMITE_CUDA_INCLUDE` may point directly to the
directory containing `vector_functions.h`.

### A CUDA extension targets the wrong GPU

Re-run the setup with the correct single value in `TORCH_CUDA_ARCH_LIST`.
For example, an RTX 4090 uses `8.9`.

### Compilation runs out of memory

The tiny-cuda-nn build uses at most two parallel jobs by default. Reduce this
further with:

```bash
MAX_JOBS=1 bash scripts/setup_env.sh
```

### OptiX headers are rejected

Check that `OPTIX_PATH/include/optix.h` exists and that it comes from OptiX SDK
7.6. The setup embeds these headers into Python-OptiX, but the NVIDIA driver is
still required at runtime.

## Quick checks

Validate a configuration without importing CUDA, accessing a dataset, or
creating an output directory:

```bash
python main_train.py -config configs/dtu.yml --dry-run
DRY_RUN=1 SCANS="24" ./scripts/datasets/dtu.sh
```

After [extracting NeRF Synthetic](../README.md#datasets), run one GPU training
iteration on Hotdog in a new output directory:

```bash
python main_train.py \
  -config configs/nerf_synthetic.yml \
  --save_dir smoke_hotdog \
  --arg_names training.n_iters training.skip_final_eval \
  --arg_values 1 true
```

## Tests

Run the regression tests from the repository root:

```bash
python -m pytest -q tests
```

The full suite requires an NVIDIA GPU and the reference CUDA and OptiX
environment. On CPU, pytest skips CUDA tests and, if `simple_knn` is unavailable,
tests that depend on that extension.

For a CPU-only check, select **Actions → CPU tests → Run workflow** on GitHub.
The workflow sets up its own lightweight environment. No second local Conda
environment is needed.
