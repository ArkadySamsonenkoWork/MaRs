"""Shared type aliases and mesh/device resolution for all sample factories."""
import typing as tp

import torch

from mars import mesher

Mesh = tp.Union[mesher.BaseMesh, int, tuple[int, int], None]
Linewidth = tp.Optional[tp.Union[float, torch.Tensor]]
HamiltonianStrain = tp.Optional[tp.Union[float, tp.Sequence[float], torch.Tensor]]


def _prepare_mesh(mesh: Mesh) -> tuple[Mesh, torch.device, torch.dtype]:
    """Resolve the mesh, device, and precision for a sample factory."""
    if isinstance(mesh, mesher.BaseMesh):
        rotations = mesh.rotation_matrices
        if rotations is None:
            return mesh, torch.device("cpu"), torch.float64
        return mesh, rotations.device, rotations.dtype
    if isinstance(mesh, int):
        mesh = (mesh, mesh)
    return mesh, torch.device("cpu"), torch.float64
