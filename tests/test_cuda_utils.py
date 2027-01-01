import pytest

from utils.cuda_utils import CudaHeaderError, find_cuda_include, optix_nvrtc_compile_flags


def test_explicit_cuda_include_has_priority(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / "vector_functions.h").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMITE_CUDA_INCLUDE", str(explicit))

    assert find_cuda_include() == explicit.resolve()


def test_missing_cuda_header_reports_checked_paths(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    monkeypatch.setenv("HERMITE_CUDA_INCLUDE", str(missing))
    monkeypatch.setenv("CUDA_HOME", str(missing))
    monkeypatch.setenv("CUDA_PATH", str(missing))
    monkeypatch.setenv("CONDA_PREFIX", str(missing))

    with pytest.raises(CudaHeaderError, match="definitely_missing_header.h") as error:
        find_cuda_include(required_header="definitely_missing_header.h")

    assert str(missing.resolve()) in str(error.value)


def test_optix_flags_include_cuda_headers(tmp_path, monkeypatch):
    include = tmp_path / "include"
    include.mkdir()
    (include / "vector_functions.h").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMITE_CUDA_INCLUDE", str(include))

    class Module:
        @staticmethod
        def get_default_nvrtc_compile_flags():
            return ("--use_fast_math",)

    class Optix:
        pass

    Optix.Module = Module

    flags = optix_nvrtc_compile_flags(Optix)

    assert flags == ("--use_fast_math", f"-I{include.resolve()}")
