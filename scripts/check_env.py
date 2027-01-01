"""Fail-fast diagnostic for the published Hermite reconstruction environment."""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
import platform
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


REFERENCE = {
    "python": (3, 10),
    "torch": "2.5.0",
    "cuda": "12.4",
    "optix": "1.0.0",
}

REQUIRED_MODULES = {
    "torch": "PyTorch",
    "torchvision": "torchvision",
    "cupy": "CuPy",
    "cuda": "cuda-python",
    "optix": "python-optix",
    "simple_knn._C": "simple-knn",
    "tinycudann": "tiny-cuda-nn",
    "OpenGL.GL": "PyOpenGL",
    "glfw": "glfw",
    "imgui": "imgui",
    "cv2": "OpenCV",
    "open3d": "Open3D",
    "point_cloud_utils": "point-cloud-utils",
    "scipy": "SciPy",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "trimesh": "trimesh",
    "mcubes": "PyMCubes",
    "omegaconf": "OmegaConf",
    "pycolmap": "pycolmap",
    "lpipsPyTorch": "vendored lpipsPyTorch",
}


def ubuntu_version():
    release = Path("/etc/os-release")
    if not release.is_file():
        return None
    values = {}
    for line in release.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip('"')
    return values.get("ID"), values.get("VERSION_ID")


def check_imports(failures, imports_only=False):
    imported = {}
    for module, package in REQUIRED_MODULES.items():
        if imports_only and module == "tinycudann":
            print("tiny-cuda-nn import: deferred (requires a visible CUDA device)")
            continue
        try:
            imported[module] = importlib.import_module(module)
        except Exception as exc:
            failures.append(f"{package} ({module}): {exc}")
    return imported


def check_versions(imported, failures):
    if sys.version_info[:2] != REFERENCE["python"]:
        failures.append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} is active; "
            f"the reference requires {REFERENCE['python'][0]}.{REFERENCE['python'][1]}"
        )
    torch = imported.get("torch")
    if torch is not None:
        if not str(torch.__version__).startswith(REFERENCE["torch"]):
            failures.append(f"PyTorch {torch.__version__} is active; expected {REFERENCE['torch']}.x")
        if torch.version.cuda != REFERENCE["cuda"]:
            failures.append(f"PyTorch CUDA runtime is {torch.version.cuda}; expected {REFERENCE['cuda']}")
    optix = imported.get("optix")
    if optix is not None and not str(getattr(optix, "__version__", "")).startswith(REFERENCE["optix"]):
        failures.append(f"python-optix is {getattr(optix, '__version__', 'unknown')}; expected {REFERENCE['optix']}")


def check_cuda_headers(failures):
    try:
        from utils.cuda_utils import find_cuda_include

        include = find_cuda_include()
        print(f"CUDA headers: {include}")
    except Exception as exc:
        failures.append(str(exc))
    prefix = Path(sys.prefix)
    broken = [path for path in (prefix / "targets" / "x86_64-linux" / "include").rglob("*") if path.is_symlink() and not path.exists()]
    if broken:
        failures.append(f"CUDA include tree contains {len(broken)} broken symbolic link(s), e.g. {broken[0]}")


def check_gpu(imported, failures):
    torch = imported.get("torch")
    if torch is None:
        return
    if not torch.cuda.is_available():
        failures.append("PyTorch cannot access an NVIDIA CUDA device")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}; capability: {torch.cuda.get_device_capability(0)}")
    try:
        x = torch.ones(16, device="cuda")
        if float(x.sum()) != 16.0:
            failures.append("PyTorch CUDA arithmetic returned an unexpected result")
    except Exception as exc:
        failures.append(f"PyTorch CUDA smoke test: {exc}")

    cupy = imported.get("cupy")
    if cupy is not None:
        try:
            kernel = cupy.RawKernel('extern "C" __global__ void add(float* x) { x[0] += 1.0f; }', "add")
            value = cupy.zeros(1, dtype=cupy.float32)
            kernel((1,), (1,), (value,))
            if float(value.get()[0]) != 1.0:
                failures.append("CuPy NVRTC smoke test returned an unexpected result")
        except Exception as exc:
            failures.append(f"CuPy NVRTC smoke test: {exc}")

    tcnn = imported.get("tinycudann")
    if tcnn is not None:
        try:
            network = tcnn.Network(
                n_input_dims=8,
                n_output_dims=4,
                network_config={
                    "otype": "FullyFusedMLP",
                    "activation": "ReLU",
                    "output_activation": "None",
                    "n_neurons": 16,
                    "n_hidden_layers": 1,
                },
            )
            output = network(torch.zeros((8, 8), device="cuda"))
            if output.shape != (8, 4):
                failures.append(f"tiny-cuda-nn returned shape {tuple(output.shape)}")
        except Exception as exc:
            failures.append(f"tiny-cuda-nn smoke test: {exc}")


def check_optix_compile(imported, failures):
    optix = imported.get("optix")
    if optix is None:
        return
    try:
        from optix_raycasting import optix_utils

        logger = optix.Logger(logging.getLogger("hermite.env_check.optix"))
        context = optix.DeviceContext(
            validation_mode=False,
            log_callback_function=logger,
            log_callback_level=1,
        )
        pipeline_options = optix.PipelineCompileOptions(
            traversable_graph_flags=optix.TraversableGraphFlags.ALLOW_SINGLE_GAS,
            num_payload_values=4,
            num_attribute_values=0,
            exception_flags=optix.ExceptionFlags.NONE,
            pipeline_launch_params_variable_name="params",
        )
        optix_utils.create_module(context, pipeline_options, stage="forward")
        print("OptiX NVRTC module: OK")
    except Exception as exc:
        failures.append(f"OptiX NVRTC module compilation: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--imports-only", action="store_true", help="Skip GPU and OptiX compilation checks.")
    parser.add_argument("--strict-platform", action="store_true", help="Fail unless running on Ubuntu 22.04.")
    args = parser.parse_args(argv)

    failures = []
    warnings = []
    detected = ubuntu_version()
    if detected != ("ubuntu", "22.04"):
        message = f"Detected {detected or platform.platform()}; published reference is Ubuntu 22.04 LTS"
        (failures if args.strict_platform else warnings).append(message)

    imported = check_imports(failures, imports_only=args.imports_only)
    check_versions(imported, failures)
    check_cuda_headers(failures)
    if not args.imports_only:
        check_gpu(imported, failures)
        check_optix_compile(imported, failures)

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    if failures:
        print("\nEnvironment check failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("Hermite reconstruction reference environment: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
