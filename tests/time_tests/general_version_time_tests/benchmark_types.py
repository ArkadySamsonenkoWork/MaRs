import typing as tp
from pathlib import Path

import numpy as np

path_type = tp.Union[str, Path]
json_object_type = tp.Dict[str, tp.Any]
field_sweep_type = tp.Tuple[float, float, int]
field_sweeps_type = tp.Union[tp.Sequence[float], tp.Mapping[str, tp.Sequence[float]]]
broadening_type = tp.Mapping[str, tp.Any]
comparison_type = tp.Dict[str, tp.Optional[float]]
run_plan_type = tp.Tuple[
    str, int, json_object_type, field_sweep_type, json_object_type,
    json_object_type, np.ndarray, np.ndarray,
]
