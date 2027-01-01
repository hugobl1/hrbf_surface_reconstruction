"""Resolve CUDA development headers for runtime NVRTC compilation."""

from __future__ import annotations

import os
from pathlib import Path
import sys


class CudaHeaderError(RuntimeError):
    pass


def cuda_include_candidates():
    """Return ordered, de-duplicated CUDA include directory candidates."""
    roots = []
    explicit = os.environ.get("HERMITE_CUDA_INCLUDE")
    if explicit:
        roots.append(Path(explicit))
    for variable in ("CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"):
        value = os.environ.get(variable)
        if value:
            root = Path(value)
            roots.extend((root / "targets" / "x86_64-linux" / "include", root / "include"))
    prefix = Path(sys.prefix)
    roots.extend((prefix / "targets" / "x86_64-linux" / "include", prefix / "include"))
    roots.extend((Path("/usr/local/cuda/include"), Path("/usr/include")))

    result = []
    seen = set()
    for path in roots:
        key = str(path.expanduser().resolve(strict=False))
        if key not in seen:
            seen.add(key)
            result.append(Path(key))
    return result


def find_cuda_include(required_header="vector_functions.h"):
    checked = []
    for directory in cuda_include_candidates():
        checked.append(str(directory / required_header))
        if (directory / required_header).is_file():
            return directory
    raise CudaHeaderError(
        f"CUDA development header {required_header!r} was not found. Checked:\n  - "
        + "\n  - ".join(checked)
        + "\nRecreate the reference environment with scripts/setup_env.sh or set "
        "HERMITE_CUDA_INCLUDE to the directory containing this header."
    )


def optix_nvrtc_compile_flags(optix_module):
    """Return Python-OptiX default NVRTC flags plus the active CUDA headers."""
    flags = tuple(optix_module.Module.get_default_nvrtc_compile_flags())
    include_flag = f"-I{find_cuda_include()}"
    return flags if include_flag in flags else flags + (include_flag,)
