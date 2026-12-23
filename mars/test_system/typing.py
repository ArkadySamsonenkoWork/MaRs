import typing as tp

import numpy as np
import torch
from .. import mesher, spin_model

mesh_type = tp.Optional[tp.Union[mesher.BaseMesh, int, tp.Tuple[int, int]]]
device_type = tp.Union[str, torch.device]
linewidth_type = tp.Optional[tp.Union[float, torch.Tensor]]
strain_type = tp.Optional[tp.Union[float, tp.Sequence[float], torch.Tensor]]
interaction_value_type = tp.Union[float, tp.Sequence[float]]
reference_parameters_type = tp.Dict[str, interaction_value_type]
frame_type = tp.Optional[tp.Union[torch.Tensor, tp.Sequence[float]]]
basis_type = tp.Union[str, torch.Tensor]
pair_basis_type = tp.Optional[tp.Union[str, tp.Tuple[str, str]]]
rng_type = tp.Optional[np.random.Generator]
field_sweep_type = tp.Tuple[float, float, int]
spin_dims_type = tp.Tuple[int, int, int, int]
coupling_type = tp.Tuple[int, int, float]
context_basis_names_type = tp.Tuple[str, ...]
sample_quad_type = tp.Tuple[
    spin_model.SolidSample, spin_model.SolidSample,
    spin_model.SolidSample, spin_model.SolidSample,
]
tensor_input_type = tp.Union[float, np.ndarray, tp.Sequence[float], torch.Tensor]
