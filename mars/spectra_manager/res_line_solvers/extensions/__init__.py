from pathlib import Path
import os
from threading import Lock
import warnings
import typing as tp

import torch


_lock = Lock()
_failed_libraries: set[Path] = set()
_NativeScreen = tp.Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
     tp.Optional[torch.Tensor], tp.Optional[torch.Tensor]],
    torch.Tensor,
]


def library_path(backend: tp.Literal["cpu", "cuda"]) -> Path:
    """Return the locally built screening library path."""
    suffix = ".pyd" if os.name == "nt" else ".so"
    return Path(__file__).with_name(f"mars_resfield_{backend}{suffix}")


def screening_operator(name: str, device: torch.device) -> tp.Optional[_NativeScreen]:
    """Look up a native screening operator for the tensor device."""
    backend = device.type
    if backend not in ("cpu", "cuda"):
        return None
    wanted = f"{name}_{backend}"
    operation = getattr(torch.ops.mars_resfield, wanted, None)
    if operation is not None:
        return operation
    path = library_path(backend)
    if not path.is_file():
        return None
    with _lock:
        operation = getattr(torch.ops.mars_resfield, wanted, None)
        if operation is not None or path in _failed_libraries:
            return operation
        try:
            torch.ops.load_library(str(path))
        except (OSError, RuntimeError) as error:
            _failed_libraries.add(path)
            warnings.warn(f"MaRs uses PyTorch screening on {backend}: {error}", RuntimeWarning, stacklevel=2)
        return getattr(torch.ops.mars_resfield, wanted, None)
