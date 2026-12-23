import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import typing as tp
from tempfile import TemporaryDirectory

import torch

from . import library_path


def build(backend: tp.Literal["cpu", "cuda"]) -> Path:
    """Build the specified backend and return the path used by ResField."""
    from torch.utils import cpp_extension

    if backend not in ("cpu", "cuda"):
        raise ValueError("Choose the CPU or CUDA extension.")
    if backend == "cuda" and torch.version.cuda is None:
        raise RuntimeError("The CUDA extension requires CUDA-enabled PyTorch.")
    target = library_path(backend)
    source = target.with_name("interval_candidates.cu" if backend == "cuda" else "interval_candidates.cpp")
    with TemporaryDirectory(prefix="mars_resfield_", dir=target.parent) as folder:
        temporary = Path(folder) / target.name
        if backend == "cpu" and sys.platform.startswith("linux") and shutil.which("ninja") is None:
            subprocess.run([
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17", "-O3", "-fPIC", "-shared", "-Wl,--no-undefined",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                *(f"-I{path}" for path in cpp_extension.include_paths()),
                str(source), *(f"-L{path}" for path in cpp_extension.library_paths()),
                "-ltorch_cpu", "-ltorch", "-lc10", "-o", str(temporary),
            ], check=True)
        else:
            built = cpp_extension.load(
                name=f"mars_resfield_{backend}", sources=[str(source)],
                extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "--fmad=false"],
                with_cuda=backend == "cuda", is_python_module=False,
            )
            shutil.copyfile(built, temporary)
        temporary.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda"))
