import itertools
import math
import pathlib
from dataclasses import dataclass
import warnings

import typing as tp
import numpy as np
import torch
import scipy.io

from .. import particles, utils
from ..spin_model import BaseSample, SpinSystem, Interaction, DEInteraction, SolidSample
from ..spectra_manager import BaseResSpectra, StationarySpectra, StationaryFreqSpectra


from ..serialization import serialization


_EASYSPIN_SAVE_WARNING = (
    "Not all MaRs objects can be saved to EasySpin format. "
    "Computational parameters (e.g. thresholds, EasySpin Opt) are not saved. "
    "Such save support will not continue to develop in MaRs"
)

_EASYSPIN_LOAD_WARNING = (
    "Not all EasySpin objects can be loaded into MaRs. "
    "Computational parameters (e.g. thresholds, EasySpin Opt) are not loaded. "
    "Such load support will not continue to develop in MaRs"
)


class EasySpinSaverSampleDict:
    hz_to_MHz = 1e-6
    T_to_mT = 1e3
    g_easy_spin_strain_converter = 1.0

    def get_dict(self, sample: BaseSample, frequency_sweep: bool = False) -> dict[str, tp.Any]:
        """Export sample parameters using the linewidth units of the sweep."""
        return self._serialize_sample(sample, frequency_sweep=frequency_sweep)

    def _serialize_sample(self, sample: BaseSample, frequency_sweep: bool = False) -> dict[str, tp.Any]:
        """Export spin system, Hamiltonian strain and FWHM linewidths."""
        if sample.base_spin_system.config_shape:
            raise ValueError("EasySpin export requires an unbatched spin system")
        if getattr(sample.base_spin_system, "is_artificial", False):
            raise NotImplementedError("EasySpin cannot represent custom spin operators or direct-sum systems")
        lorentz = 0.0 if sample.lorentz is None else self._convert_tensor(sample.lorentz).item()
        gauss = 0.0 if sample.gauss is None else self._convert_tensor(sample.gauss).item()
        if not np.all(np.isfinite([gauss, lorentz])) or min(gauss, lorentz) < 0:
            raise ValueError("Linewidths must be finite and nonnegative")
        mesh = getattr(sample, "mesh", None)
        if mesh is not None and getattr(mesh, "disordered", True) is False:
            warnings.warn("Single-crystal orientation is not exported to EasySpin", UserWarning, stacklevel=2)
        if getattr(sample, "molecular_rot_matrix", None) is not None:
            warnings.warn("Sample molecular-frame rotation is not exported to EasySpin", UserWarning, stacklevel=2)
        sys_dict = self._serialize_spin_system(sample.base_spin_system)
        if sample.base_ham_strain is not None:
            sys_dict["HStrain"] = self._convert_tensor(sample.base_ham_strain) * self.hz_to_MHz
        scale = self.hz_to_MHz if frequency_sweep else self.T_to_mT
        sys_dict["lw"] = np.array([gauss, lorentz], dtype=np.float64) * scale
        return sys_dict

    def _serialize_spin_system(self, spin_system: SpinSystem) -> tp.Dict[str, tp.Any]:
        electrons = spin_system.electrons
        g_tensors = spin_system.g_tensors
        nuclei = spin_system.nuclei
        electron_nuclei = spin_system.electron_nuclei
        electron_electron = spin_system.electron_electron
        nuclei_nuclei = spin_system.nuclei_nuclei
        result = {
            **self._serialize_electrons(electrons),
            **self._serialize_nuclei(nuclei),
            **self._serialize_g_tensors(g_tensors),
            **self._serialize_electron_nuclei(electrons, nuclei, electron_nuclei),
            **self._serialize_electron_electron(electrons, electron_electron),
            **self._serialize_nuclei_nuclei(nuclei, nuclei_nuclei),
        }

        return result

    def _serialize_electrons(self, electrons: list[particles.Electron]):
        return {"S": [electron.spin for electron in electrons]}

    def _serialize_nuclei(self, nuclei: list[particles.Nucleus]):
        if nuclei:
            return {"Nucs": ",".join([nucleus.nucleus_str for nucleus in nuclei])}
        else:
            return {}

    def _convert_tensor(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert real finite tensor parameters to MATLAB-compatible doubles."""
        if tensor.is_complex() or not torch.isfinite(tensor).all():
            raise ValueError("EasySpin export requires real finite parameters")
        return tensor.detach().cpu().to(torch.float64).numpy()

    def _serialize_g_tensors(self, g_interactions: list[Interaction]):
        g_tensors = []
        g_frames = []
        g_strains = []
        for g_interaction in g_interactions:
            g_tensors.append(self._convert_tensor(g_interaction.components))

            frame = g_interaction.frame
            frame = self._convert_tensor(frame) if frame is not None else np.array([0.0, 0.0, 0.0])
            g_frames.append(frame)

            strain = g_interaction.strain
            g_strain = self._convert_tensor(strain) if strain is not None else np.array([0.0, 0.0, 0.0])
            g_strains.append(g_strain)

        return {"g": np.array(g_tensors),
                "gStrain": np.array(g_strains) / self.g_easy_spin_strain_converter, "gFrame": np.array(g_frames)}

    def _serialize_electron_nuclei(self,
                                   electrons,
                                   nuclei: list[particles.Nucleus],
                                   electron_nuclei: list[tuple[int, int, Interaction]]
    ):

        num_electrons = len(electrons)
        num_nuclei = len(nuclei)

        tensors = np.zeros((num_nuclei, num_electrons * 3), dtype=np.float64)
        strains = np.zeros((num_nuclei, num_electrons * 3), dtype=np.float64)
        frames = np.zeros((num_nuclei, num_electrons * 3), dtype=np.float64)

        if electron_nuclei:

            interaction_dict = {}
            for el_idx, nuc_idx, interaction in electron_nuclei:
                if (el_idx, nuc_idx) in interaction_dict:
                    raise NotImplementedError("Multiple hyperfine interactions for the same pair cannot be exported separately")
                interaction_dict[(el_idx, nuc_idx)] = interaction

            for el_idx in range(num_electrons):
                for nuc_idx in range(num_nuclei):

                    start_pos = el_idx * 3

                    if (el_idx, nuc_idx) in interaction_dict:
                        interaction = interaction_dict[(el_idx, nuc_idx)]

                        strain = interaction.strain
                        strain = self._convert_tensor(strain) if strain is not None else [0, 0, 0]

                        tensors[nuc_idx, start_pos:start_pos + 3] = self._convert_tensor(interaction.components)
                        frames[nuc_idx, start_pos:start_pos + 3] = (
                            self._convert_tensor(interaction.frame) if interaction.frame is not None else 0.0
                        )
                        strains[nuc_idx, start_pos:start_pos + 3] = strain
            if np.any(strains):
                warnings.warn("Nonzero hyperfine strain is not exported to EasySpin", UserWarning, stacklevel=2)
            return {"A": tensors * self.hz_to_MHz, "AFrame": frames}
        else:
            return {}

    def _serialize_electron_electron(self,
                                     electrons,
                                     electron_electron: list[tuple[int, int, Interaction]]
                                     ):

        zfs_flag = False
        num_electrons = len(electrons)
        J_tensor = np.zeros(int(num_electrons * (num_electrons - 1) / 2), dtype=np.float64)
        dipole_tensor = np.zeros((int(num_electrons * (num_electrons - 1) / 2), 3), dtype=np.float64)
        dipole_frame_tensor = np.zeros((int(num_electrons * (num_electrons - 1) / 2), 3), dtype=np.float64)

        zfs_array = np.zeros((int(num_electrons), 2), dtype=np.float64)
        zfs_frame = np.zeros((int(num_electrons), 3), dtype=np.float64)
        zfz_strain = np.zeros((int(num_electrons), 2), dtype=np.float64)

        coupling_dict = {}
        zero_field = {}
        for el_idx_1, el_idx_2, interaction in electron_electron:
            if el_idx_1 != el_idx_2:
                pair = (min(el_idx_1, el_idx_2), max(el_idx_1, el_idx_2))
                if pair in coupling_dict:
                    raise NotImplementedError("Multiple interactions for one electron pair are not supported")
                coupling_dict[pair] = interaction
            else:
                pair = (el_idx_1, el_idx_2)
                if pair in zero_field:
                    raise NotImplementedError("Multiple ZFS interactions for one electron are not supported")
                zero_field[pair] = interaction
        position_zfs = 0
        position_dip_dip = 0
        for el_idx_1 in range(num_electrons):
            for el_idx_2 in range(el_idx_1, num_electrons):

                if (el_idx_1, el_idx_2) in coupling_dict:
                    interaction = coupling_dict[(el_idx_1, el_idx_2)]

                    if interaction.strain is not None and torch.any(interaction.strain != 0):
                        warnings.warn("Electron pair strain is not exported to EasySpin", UserWarning, stacklevel=2)
                    tensor = self._convert_tensor(interaction.components)
                    J = np.mean(tensor)
                    dip = tensor - J

                    J_tensor[position_dip_dip] = J
                    dipole_tensor[position_dip_dip] = dip
                    dipole_frame_tensor[position_dip_dip] = (
                        self._convert_tensor(interaction.frame) if interaction.frame is not None else 0.0
                    )

                if (el_idx_1, el_idx_2) in zero_field:
                    zfs_flag = True
                    interaction = zero_field[(el_idx_1, el_idx_2)]

                    tensor = self._convert_tensor(interaction.components)
                    frame = self._convert_tensor(interaction.frame) if interaction.frame is not None else np.zeros(3)

                    strain = interaction.strain
                    strain = self._convert_tensor(strain) if strain is not None else [0, 0]

                    tensor = tensor - np.mean(tensor)
                    if np.any(strain) and (not isinstance(interaction, DEInteraction) or np.shape(strain) != (2,)):
                        raise NotImplementedError("Only D/E strain can be exported as EasySpin DStrain")
                    D = 3 * tensor[-1] / 2
                    E = (tensor[0] - tensor[1]) / 2

                    zfs_array[position_zfs] = np.array([D, E])
                    zfs_frame[position_zfs] = frame

                    D_str = strain[0]
                    E_str = strain[1]

                    zfz_strain[position_zfs] = np.array([D_str, E_str])

                if el_idx_1 == el_idx_2:
                    position_zfs += 1
                else:
                    position_dip_dip += 1

        out_dict = {}
        if zfs_flag:
            out_dict = {"D": np.array(zfs_array) * self.hz_to_MHz, "DFrame": np.array(zfs_frame),
                        "DStrain": np.array(zfz_strain) * self.hz_to_MHz}

        if num_electrons > 1:
            out_dict["dip"] = dipole_tensor * self.hz_to_MHz
            out_dict["J"] = J_tensor * self.hz_to_MHz
            out_dict["eeFrame"] = dipole_frame_tensor

        return out_dict

    def _serialize_nuclei_nuclei(self, nuclei: list[particles.Nucleus],
                                 nuclei_nuclei: list[tuple[int, int, Interaction]]) -> dict[str, tp.Any]:
        """Export principal values for nuclear quadrupole and distinct-nucleus interactions."""
        n = len(nuclei)
        pairs = list(itertools.combinations(range(n), 2))
        q = np.zeros((n, 3), dtype=np.float64)
        q_frames = np.zeros_like(q)
        nn = np.zeros((len(pairs), 3), dtype=np.float64)
        nn_frames = np.zeros_like(nn)
        out = {}
        seen = set()
        for i, j, interaction in nuclei_nuclei:
            pair = tuple(sorted((i, j)))
            if pair in seen:
                raise NotImplementedError("Multiple interactions for one nuclear pair are not supported")
            seen.add(pair)
            components = self._convert_tensor(interaction.components)
            frame = self._convert_tensor(interaction.frame) if interaction.frame is not None else np.zeros(3)
            if components.shape != (3,) or frame.shape != (3,):
                raise ValueError("Expected three nuclear interaction principal values and Euler angles")
            if interaction.strain is not None and torch.any(interaction.strain != 0):
                raise NotImplementedError("Nuclear interaction strain is not supported by this exporter")
            if i == j:
                q[i], q_frames[i] = components, frame
                out.update(Q=q * self.hz_to_MHz, QFrame=q_frames)
            else:
                k = pairs.index(tuple(sorted((i, j))))
                nn[k], nn_frames[k] = components, frame
                out.update(nn=nn * self.hz_to_MHz, nnFrame=nn_frames)
        return out


def _finite_scalar(value: tp.Any, name: str) -> float:
    """Read a single finite real value without selecting an arbitrary batch element."""
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.numel() != 1:
            raise ValueError(f"{name} must be a real scalar")
        value = value.detach().cpu().item()
    array = np.asarray(value)
    if array.size != 1 or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a real scalar")
    number = float(array.item())
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _harmonic(value: tp.Any) -> int:
    """Validate the supported EasySpin detection harmonics without truncation."""
    number = _finite_scalar(value, "Harmonic")
    if number not in (0, 1, 2):
        raise ValueError("EasySpin Harmonic must be 0, 1 or 2")
    return int(number)


def _validate_sweep_grid(axis: torch.Tensor) -> None:
    """Require a grid representable by EasySpin Range and nPoints."""
    if axis.ndim != 1 or axis.numel() < 2 or not axis.is_floating_point() or not torch.isfinite(axis).all():
        raise ValueError("EasySpin requires a finite one-dimensional floating point grid")
    expected = torch.linspace(axis[0], axis[-1], axis.numel(), device=axis.device, dtype=torch.float64)
    tolerance = 2 * torch.finfo(axis.dtype).eps * float(axis.abs().max())
    if not torch.all(axis[1:] > axis[:-1]) or not torch.allclose(axis.to(torch.float64), expected, rtol=0, atol=tolerance):
        raise ValueError("EasySpin Range requires a strictly increasing uniform grid")


class EasySpinCreatorDict:
    """Converts a spectra manager to an EasySpin-compatible Exp dictionary."""
    hz_to_ghz = 1e-9
    def get_dict(self, creator: BaseResSpectra, *, frequency_sweep: tp.Optional[bool] = None) -> dict[str, tp.Any]:
        """Export fixed resonance parameter, temperature and detection harmonic.

        Infer the sweep from the actual stationary manager if no sweep is supplied.
        """
        if not isinstance(creator, StationarySpectra):
            raise NotImplementedError("EasySpin export supports stationary spectra managers only")
        creator_frequency_sweep = isinstance(creator, StationaryFreqSpectra)
        if frequency_sweep is not None and frequency_sweep != creator_frequency_sweep:
            raise ValueError("The sweep type does not match the spectra manager")
        frequency_sweep = creator_frequency_sweep
        out = {}
        temperature = getattr(getattr(creator, "intensity_calculator", None), "temperature", None)
        if temperature is not None:
            out["Temperature"] = _finite_scalar(temperature, "temperature")
        fixed = _finite_scalar(creator.resonance_parameter, "resonance_parameter")
        if frequency_sweep:
            out["Field"] = fixed * 1e3
        else:
            out["mwFreq"] = fixed * self.hz_to_ghz
        out["Harmonic"] = float(_harmonic(creator.spectra_processor.spectra_integrator.harmonic))
        return out


def parse_field(field: tp.Optional[torch.Tensor], freq: tp.Optional[torch.Tensor] = None) ->\
        tp.Optional[serialization.ExperimentalParameters]:
    """Parse a uniform magnetic field tensor into ExperimentalParameters.

    :param field: The magnetic field tensor in Tesla. Shape (N,).
    :param freq: The resonance frequency tensor.
    :return: An ExperimentalParameters instance or None if field is None.
    """
    if field is None:
        return None

    _validate_sweep_grid(field)
    return serialization.ExperimentalParameters.parse_grid(
        grid=field, resonance_parameter=freq, sweep_type="field"
    )


def save_easyspin(filepath: tp.Union[str, pathlib.Path], sample: tp.Optional[BaseSample],
                  spectra_creator: tp.Optional[BaseResSpectra], field: tp.Optional[torch.Tensor], *,
                  frequency: tp.Optional[torch.Tensor] = None,
                  initial_populations: tp.Optional[tp.Union[torch.Tensor, tp.Sequence[float]]] = None,
                  population_basis: str = "eigen",
                  mw_mode: tp.Optional[tp.Union[str, tp.Tuple[tp.Sequence[float], str]]] = None) -> None:
    """Save EasySpin Sys and Exp structures for a field or frequency sweep.

    :param field: Swept field in T.
    :param frequency: Swept frequency in Hz, mutually exclusive with field.
    :param initial_populations: Explicit nonthermal population vector.
    :param population_basis: EasySpin basis label for the population vector.
    :param mw_mode: Resonator mode or propagation angles (rad) and polarization label.
    """
    warnings.warn(_EASYSPIN_SAVE_WARNING, UserWarning, stacklevel=2)
    if field is not None and frequency is not None:
        raise ValueError("Specify either field or frequency, not both")
    if sample is None:
        raise ValueError("EasySpin saving requires a sample")
    frequency_sweep = frequency is not None or (
        field is None and isinstance(spectra_creator, StationaryFreqSpectra)
    )
    if frequency_sweep and spectra_creator is None:
        raise ValueError("Frequency sweep requires a fixed magnetic field from the creator")
    if spectra_creator is not None:
        if not isinstance(spectra_creator, StationarySpectra):
            raise NotImplementedError("EasySpin export supports stationary spectra managers only")
        if isinstance(spectra_creator, StationaryFreqSpectra) != frequency_sweep:
            raise ValueError("Use frequency= for StationaryFreqSpectra and field= for a field sweep")
    sys_dict = EasySpinSaverSampleDict().get_dict(sample, frequency_sweep=frequency_sweep)
    exp = (EasySpinCreatorDict().get_dict(spectra_creator, frequency_sweep=frequency_sweep)
           if spectra_creator is not None else {})
    axis = frequency if frequency_sweep else field
    if axis is not None:
        _validate_sweep_grid(axis)
        bounds = axis[[0, -1]].detach().cpu().to(torch.float64).numpy()
        exp["mwRange" if frequency_sweep else "Range"] = bounds * (1e-9 if frequency_sweep else 1e3)
        exp["nPoints"] = float(axis.numel())
    if initial_populations is not None:
        if ((isinstance(initial_populations, torch.Tensor) and initial_populations.is_complex()) or
                (not isinstance(initial_populations, torch.Tensor) and np.iscomplexobj(initial_populations))):
            raise ValueError("initial_populations must be real")
        populations = (initial_populations.detach().cpu().to(torch.float64).numpy()
                       if isinstance(initial_populations, torch.Tensor)
                       else np.asarray(initial_populations, dtype=np.float64))
        if populations.ndim != 1 or populations.size == 0 or not np.isfinite(populations).all():
            raise ValueError("initial_populations must be a nonempty finite vector")
        if population_basis not in ("uncoupled", "coupled", "eigen", "zerofield", "xyz"):
            raise ValueError(f"Unsupported EasySpin population basis: {population_basis}")
        electron_dim = math.prod(int(2 * electron.spin + 1) for electron in sample.base_spin_system.electrons)
        if populations.size not in (electron_dim, sample.spin_system_dim):
            raise ValueError("initial_populations length must match the electron or full spin-system dimension")
        state = np.empty((1, 2), dtype=object)
        state[0, 0], state[0, 1] = populations, population_basis
        sys_dict["initState"] = state
        exp.pop("Temperature", None)
    if isinstance(mw_mode, str):
        if mw_mode not in ("perpendicular", "parallel"):
            raise ValueError("Resonator mw_mode must be perpendicular or parallel")
        exp["mwMode"] = mw_mode
    elif mw_mode is not None:
        angles, mode = mw_mode
        angles = np.asarray(angles, dtype=np.float64)
        if angles.shape != (2,) or not np.isfinite(angles).all():
            raise ValueError("mw_mode requires two finite propagation angles")
        cell = np.empty((1, 2), dtype=object)
        cell[0, 0], cell[0, 1] = angles, mode
        exp["mwMode"] = cell
    path = pathlib.Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(path, {"Sys": sys_dict, "Exp": exp}, oned_as="row")


def _linewidths(sample_dict: tp.Dict[str, tp.Any], frequency_sweep: bool) -> tp.Tuple[float, float]:
    """Read Gaussian and Lorentzian FWHM values in the MaRs sweep units.

    A scalar is Gaussian. The input pair is ordered Gaussian, Lorentzian.
    """
    key = "lw" if "lw" in sample_dict else "lwpp"
    raw = sample_dict.get(key, [0.0, 0.0])
    if np.iscomplexobj(raw):
        raise ValueError(f"{key} must be real")
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    if values.size not in (1, 2) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{key} must contain one or two finite nonnegative linewidths")
    gauss, lorentz = float(values[0]), float(values[1]) if values.size == 2 else 0.0
    if key == "lwpp":
        gauss *= math.sqrt(2 * math.log(2))
        lorentz *= math.sqrt(3)
    scale = 1e6 if frequency_sweep else 1e-3
    return gauss * scale, lorentz * scale


def _principal_rows(value: tp.Any, rows: int, name: str, short: bool = True) -> np.ndarray:
    """Normalize principal-value arrays, rejecting unsupported full matrices.

    Each row corresponds to one particle or interaction. For short=True,
    one component is isotropic and two are axial (perpendicular, parallel).
    """
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(1, -1) if rows == 1 else array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] != rows or not np.isfinite(array).all():
        raise ValueError(f"Unexpected {name} dimensions; expected {rows} rows of principal values")
    if short and array.shape[1] == 1:
        return np.repeat(array, 3, axis=1)
    if short and array.shape[1] == 2:
        return array[:, [0, 0, 1]]
    if array.shape[1] != 3:
        raise ValueError(f"Unsupported {name} representation; expected three components per row")
    return array


class EasySpinLoaderSampleDict:
    """Reconstructs BaseSample objects from EasySpin dictionary representations."""
    g_easy_spin_strain_converter = 1.0

    def load_easy_spin(self, sample_dict: dict[str, tp.Any],
                       device: torch.device = torch.device("cpu"),
                       dtype: torch.dtype = torch.float32,
                       frequency_sweep: bool = False,
                       ) -> BaseSample:
        """Reconstruct the sample using the linewidth units of its sweep."""
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        MHz_to_hz = 1e6
        gauss_value, lorentz_value = _linewidths(sample_dict, frequency_sweep)
        gauss = torch.as_tensor(gauss_value, device=device, dtype=dtype)
        lorentz = torch.as_tensor(lorentz_value, device=device, dtype=dtype)

        spin_system = self._deserialize_easyspin_spin_system(sample_dict, device=device, dtype=dtype)

        if "HStrain" in sample_dict:
            ham_values = _principal_rows(sample_dict["HStrain"], 1, "HStrain", short=False)[0]
            ham_strain = torch.as_tensor(ham_values * MHz_to_hz, dtype=dtype, device=device)
        else:
            ham_strain = None

        return SolidSample(
            base_spin_system=spin_system, gauss=gauss, lorentz=lorentz, ham_strain=ham_strain,
            dtype=dtype, device=device
        )

    def _deserialize_easyspin_spin_system(
            self, sys_dict: dict[str, tp.Any],
            device: torch.device = torch.device("cpu"),
            dtype: torch.dtype = torch.float32,
    ) -> SpinSystem:
        complex_dtype = utils.float_to_complex_dtype(dtype)

        MHz_to_hz = 1e6
        S_list = np.asarray(sys_dict.get("S", [0.5]), dtype=np.float64).reshape(-1)
        if S_list.size == 0 or not np.isfinite(S_list).all() or np.any(S_list < 0) or np.any(2*S_list != np.round(2*S_list)):
            raise ValueError("S must contain finite nonnegative integer or half-integer spins")
        electrons = [particles.Electron(spin=float(spin), device=device, complex_dtype=complex_dtype)
                     for spin in S_list]

        nuclei = []
        if "Nucs" in sys_dict and np.asarray(sys_dict["Nucs"]).size:
            labels = str(np.asarray(sys_dict["Nucs"]).item()).split(",")
            nuclei = [particles.Nucleus(label.strip(), device=device, complex_dtype=complex_dtype)
                      for label in labels if label.strip()]

        count = len(electrons)
        g_components = _principal_rows(sys_dict.get("g", np.full((count, 1), 2.00231930436)), count, "g")
        g_strains = (_principal_rows(sys_dict.get("gStrain", np.zeros_like(g_components)), count, "gStrain")
                     * self.g_easy_spin_strain_converter)
        g_frames = _principal_rows(sys_dict.get("gFrame", np.zeros_like(g_components)), count, "gFrame", short=False)
        g_tensors = []
        for i in range(count):
            components = torch.as_tensor(g_components[i], dtype=dtype, device=device)
            strain = torch.as_tensor(g_strains[i], dtype=dtype, device=device) if np.any(g_strains) else None
            frame = torch.as_tensor(g_frames[i], dtype=dtype, device=device) if np.any(g_frames[i]) else None
            g_tensors.append(Interaction(components=components, strain=strain, frame=frame, dtype=dtype, device=device))

        spin_system = SpinSystem(electrons=electrons, nuclei=nuclei, g_tensors=g_tensors, dtype=dtype, device=device)

        if "A" in sys_dict:
            ne, nn = len(electrons), len(nuclei)
            if ne == 1:
                A_values = _principal_rows(sys_dict["A"], nn, "A")
            else:
                A_values = np.asarray(sys_dict["A"], dtype=np.float64)
                if A_values.shape != (nn, 3 * ne):
                    raise ValueError("Expected A with one row per nucleus and three columns per electron")
            A_tensor = A_values * MHz_to_hz
            A_strains = np.asarray(sys_dict.get("AStrain", np.zeros_like(A_tensor)))
            A_frames = np.asarray(sys_dict.get("AFrame", np.zeros_like(A_tensor)))
            if ne == 1:
                if nn > 1 and "AStrain" in sys_dict and A_strains.shape == (1, 3):
                    A_strains = np.vstack((A_strains, np.zeros((nn - 1, 3))))
                A_strains = _principal_rows(A_strains, nn, "AStrain")
                A_frames = _principal_rows(A_frames, nn, "AFrame", short=False)
            if np.any(A_strains) and np.any(g_strains):
                warnings.warn("EasySpin g/A strain correlations are not retained", UserWarning, stacklevel=2)
            if A_strains.shape != A_tensor.shape or A_frames.shape != A_tensor.shape:
                raise ValueError("Unexpected AStrain or AFrame dimensions")
            electron_nuclei = []
            for el_idx in range(len(electrons)):
                for nuc_idx in range(len(nuclei)):
                    start_pos = el_idx * 3
                    components = A_tensor[nuc_idx, start_pos:start_pos + 3]
                    strain_vals = A_strains[nuc_idx, start_pos:start_pos + 3] * MHz_to_hz
                    frame_vals = A_frames[nuc_idx, start_pos:start_pos + 3]
                    if np.any(components) or np.any(strain_vals):
                        strain = torch.tensor(strain_vals, dtype=dtype, device=device) if np.any(A_strains) else None
                        frame = torch.tensor(frame_vals, dtype=dtype, device=device) if np.any(frame_vals) else None
                        interaction = Interaction(components=torch.tensor(components, dtype=dtype, device=device),
                                                  strain=strain, frame=frame, dtype=dtype, device=device)
                        electron_nuclei.append((el_idx, nuc_idx, interaction))
            spin_system.electron_nuclei = electron_nuclei

        electron_electron = []
        if "J" in sys_dict or "dip" in sys_dict or "D" in sys_dict:
            self._add_easyspin_electron_electron(sys_dict, spin_system, electron_electron, device, dtype)

        nuclei_nuclei = []
        for key, pairs in (("Q", [(i, i) for i in range(len(nuclei))]),
                           ("nn", list(itertools.combinations(range(len(nuclei)), 2)))):
            if key not in sys_dict:
                continue
            values = np.asarray(sys_dict[key])
            frames = np.asarray(sys_dict.get(key + "Frame", np.zeros((len(pairs), 3))))
            if values.shape != (len(pairs), 3) or frames.shape != values.shape:
                raise ValueError(f"Expected principal values and frames for {key}")
            for k, (i, j) in enumerate(pairs):
                if np.any(values[k]):
                    components = torch.as_tensor(values[k] * MHz_to_hz, dtype=dtype, device=device)
                    frame = torch.as_tensor(frames[k], dtype=dtype, device=device)
                    nuclei_nuclei.append((i, j, Interaction(components=components, frame=frame,
                                                             dtype=dtype, device=device)))
        if nuclei_nuclei:
            spin_system.nuclei_nuclei = nuclei_nuclei
        return spin_system

    def _add_easyspin_electron_electron(self, sys_dict: dict[str, tp.Any], spin_system: SpinSystem,
                                        electron_electron: list[tuple[int, int, Interaction]],
                                        device: torch.device = torch.device("cpu"),
                                        dtype: torch.dtype = torch.float32,
                                        ):
        n = len(spin_system.electrons)
        pairs = list(itertools.combinations(range(n), 2))
        count = len(pairs)
        j = np.asarray(sys_dict.get("J", np.zeros(count))).reshape(-1)
        dip = np.asarray(sys_dict.get("dip", np.zeros((count, 3)))).reshape(-1, 3)
        frames = np.asarray(sys_dict.get("eeFrame", np.zeros((count, 3)))).reshape(-1, 3)
        if len(j) != count or len(dip) != count or len(frames) != count:
            raise ValueError("Unexpected EasySpin electron pair array dimensions")
        for k, (a, b) in enumerate(pairs):
            components = torch.as_tensor((j[k] + dip[k]) * 1e6, device=device, dtype=dtype)
            frame = torch.as_tensor(frames[k], device=device, dtype=dtype)
            if torch.any(components):
                electron_electron.append(
                    (a, b, Interaction(components=components, frame=frame, device=device, dtype=dtype)))
        if "D" in sys_dict:
            de = np.asarray(sys_dict["D"], dtype=np.float64)
            if de.size == n and de.shape in ((1, n), (n, 1), (n,)):
                de = np.column_stack((de.reshape(n), np.zeros(n)))
            elif de.shape == (n, 3):
                traceless = de - de.mean(axis=1, keepdims=True)
                de = np.column_stack((1.5 * traceless[:, 2], (traceless[:, 0] - traceless[:, 1]) / 2))
            elif de.shape != (n, 2):
                raise ValueError("Unsupported D representation; expected axial D, D/E or principal values")
            dframes = _principal_rows(sys_dict.get("DFrame", np.zeros((n, 3))), n, "DFrame", short=False)
            strains = np.asarray(sys_dict.get("DStrain", np.zeros((n, 2))))
            if strains.size == n and strains.shape in ((1, n), (n, 1), (n,)):
                strains = np.column_stack((strains.reshape(n), np.zeros(n)))
            if strains.shape != (n, 2):
                raise ValueError("Expected one D/E strain pair per electron")
            if len(de) != n or len(dframes) != n or len(strains) != n:
                raise ValueError("Expected one D/E pair per electron")
            if np.any(sys_dict.get("DStrainCorr", 0)):
                warnings.warn("EasySpin D/E strain correlations are not retained", UserWarning, stacklevel=2)
            for k in range(n):
                if np.any(de[k]) or np.any(strains[k]):
                    components = torch.as_tensor(de[k] * 1e6, device=device, dtype=dtype)
                    frame = torch.as_tensor(dframes[k], device=device, dtype=dtype)
                    strain = torch.as_tensor(strains[k] * 1e6, device=device, dtype=dtype) if np.any(strains) else None
                    electron_electron.append((k, k, DEInteraction(components=components, frame=frame, strain=strain,
                                                                  device=device, dtype=dtype)))
        spin_system.electron_electron = electron_electron


def load_mat_file(filepath: tp.Union[str, pathlib.Path]) -> tp.Dict[str, tp.Any]:
    """Load and properly parse MATLAB .mat file with structured arrays.

    :param filepath: Path to the .mat file.
    :return: Dictionary containing parsed MATLAB structures.
    """
    data = scipy.io.loadmat(filepath)
    clean_data = {k: v for k, v in data.items() if not k.startswith("__")}
    result = {}
    for key, value in clean_data.items():
        if hasattr(value, "dtype") and value.dtype.names:
            structured_dict = {}
            if value.size != 1:
                raise ValueError(f"Expected a scalar MATLAB structure for {key}")
            if value.size > 0:
                first_element = value.flat[0]
                for field_name in value.dtype.names:
                    field_data = first_element[field_name]
                    structured_dict[field_name] = field_data
            result[key] = structured_dict
        elif key == "Exp" and value.shape == (1, 1) and value.dtype == object and value[0, 0] is None:
            result[key] = {}
        else:
            result[key] = value
    for name in ("Sys", "Exp"):
        if name in result and not isinstance(result[name], dict):
            raise ValueError(f"{name} must be a scalar MATLAB structure")
    return result


def load_easyspin_creator(sample: SolidSample,
                          temperature: tp.Union[float, torch.Tensor],
                          freq: tp.Union[float, torch.Tensor],
                          device: torch.device = torch.device("cpu"),
                          dtype: torch.dtype = torch.float32,
                          harmonic: int = 1,
                          ) -> StationarySpectra:
    """Reconstruct a stationary field-sweep creator with the requested precision and harmonic."""
    return StationarySpectra(sample=sample, temperature=temperature,
                             freq=torch.as_tensor(freq, dtype=dtype, device=device),
                             harmonic=harmonic, device=device, dtype=dtype)


@dataclass
class _EasySpinParsedData:
    """Internal helper to hold parsed EasySpin data before converting to Session."""
    sample: BaseSample
    experimental_parameters: tp.Optional[serialization.ExperimentalParameters]
    polarization: tp.Optional[serialization.PolarizationParameters]


def _parse_experimental_parameters(exp: tp.Dict[str, tp.Any], device: torch.device,
                                   dtype: torch.dtype) -> tp.Optional[serialization.ExperimentalParameters]:
    """Parse a uniform EasySpin sweep, retaining its domain and harmonic.

    Frequency ranges are converted from GHz to Hz and fields from mT to T.
    """
    field_sweep = "Range" in exp or "CenterSweep" in exp or "mwFreq" in exp
    frequency_sweep = "mwRange" in exp or "mwCenterSweep" in exp or "Field" in exp
    if field_sweep and frequency_sweep:
        raise ValueError("EasySpin experiment contains both field and frequency sweep parameters")
    if not field_sweep and not frequency_sweep:
        return None
    range_key, center_key, fixed_key = (("mwRange", "mwCenterSweep", "Field") if frequency_sweep
                                         else ("Range", "CenterSweep", "mwFreq"))
    if center_key in exp:
        center_sweep = np.asarray(exp[center_key], dtype=np.float64).reshape(-1)
        if center_sweep.size != 2 or not np.isfinite(center_sweep).all():
            raise ValueError(f"{center_key} must contain finite center and width")
        bounds = center_sweep[0] + np.array([-0.5, 0.5]) * center_sweep[1]
    elif range_key in exp:
        bounds = np.asarray(exp[range_key], dtype=np.float64).reshape(-1)
    else:
        warnings.warn("No explicit EasySpin sweep range; experimental grid cannot be reconstructed", UserWarning, stacklevel=2)
        return None
    if bounds.size != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("EasySpin sweep range must contain two strictly increasing finite bounds")
    count = _finite_scalar(exp.get("nPoints", 1024), "nPoints")
    if count < 2 or not count.is_integer():
        raise ValueError("nPoints must be an integer greater than one")
    fixed_raw = exp.get(fixed_key)
    fixed = None
    if fixed_raw is not None and np.asarray(fixed_raw).size:
        fixed = torch.as_tensor(_finite_scalar(fixed_raw, fixed_key) * (1e-3 if frequency_sweep else 1e9),
                                dtype=dtype, device=device)
    harmonic_raw = exp.get("Harmonic")
    harmonic = None if harmonic_raw is None or not np.asarray(harmonic_raw).size else _harmonic(harmonic_raw)
    bounds = bounds * (1e9 if frequency_sweep else 1e-3)
    return serialization.ExperimentalParameters(
        min_pos=torch.as_tensor(bounds[0], dtype=dtype, device=device),
        max_pos=torch.as_tensor(bounds[1], dtype=dtype, device=device),
        num_points=int(count), resonance_parameter=fixed,
        sweep_type="frequency" if frequency_sweep else "field", harmonic=harmonic,
    )


def _parse_polarization(sys: tp.Dict[str, tp.Any], exp: tp.Dict[str, tp.Any],
                        device: torch.device, dtype: torch.dtype) -> tp.Optional[serialization.PolarizationParameters]:
    """Read thermal temperature or an explicit EasySpin population-vector cell.

    Density matrices and string shorthands are outside the current import schema.
    """
    if "initState" in sys:
        state = np.asarray(sys["initState"])
        if state.dtype != object or state.size != 2:
            raise NotImplementedError("Only {population_vector, basis} initState import is supported")
        vector, basis_raw = state.reshape(-1)
        values = np.asarray(vector)
        if np.iscomplexobj(values) or values.ndim > 2 or (values.ndim == 2 and min(values.shape) != 1):
            raise NotImplementedError("Initial density matrix import is not supported")
        values = values.reshape(-1)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("initState populations must be a finite nonempty vector")
        basis = str(np.asarray(basis_raw).item())
        if basis not in ("uncoupled", "coupled", "eigen", "zerofield", "xyz"):
            raise ValueError(f"Unsupported EasySpin population basis: {basis}")
        return serialization.PolarizationParameters(
            temperature=None, basis=basis, initial_populations=torch.as_tensor(values, dtype=dtype, device=device))
    temperature = exp.get("Temperature")
    if temperature is None or not np.asarray(temperature).size:
        return None
    return serialization.PolarizationParameters(
        temperature=torch.as_tensor(_finite_scalar(temperature, "Temperature"), dtype=dtype, device=device))


def _unsupported_excitation(exp: tp.Dict[str, tp.Any]) -> bool:
    """Check whether microwave excitation differs from the default resonator mode."""
    mode = np.asarray(exp.get("mwMode", "perpendicular"))
    return not (mode.size == 1 and mode.dtype.kind in ("U", "S") and str(mode.item()) == "perpendicular")


def _parse_easyspin_core(filepath: tp.Union[str, pathlib.Path],
                         device: torch.device,
                         dtype: torch.dtype,
                         reconstruct: bool = False) -> _EasySpinParsedData:
    """Parse one MATLAB file and guard against unsupported live reconstruction."""
    warnings.warn(_EASYSPIN_LOAD_WARNING, UserWarning, stacklevel=2)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    data = load_mat_file(filepath)
    if "Sys" not in data:
        raise KeyError("EasySpin file must contain a 'Sys' structure.")
    exp_data = data.get("Exp", {})
    frequency_sweep = any(key in exp_data for key in ("mwRange", "mwCenterSweep", "Field"))
    if reconstruct:
        if frequency_sweep:
            raise NotImplementedError("Frequency-sweep reconstruction requires serialized=True")
        if "initState" in data["Sys"] or _unsupported_excitation(exp_data):
            raise NotImplementedError(
                "Nonthermal populations or nondefault mwMode cannot be reconstructed automatically; use serialized=True"
            )
    exp_parameters = _parse_experimental_parameters(exp_data, device, dtype)
    sample = EasySpinLoaderSampleDict().load_easy_spin(data["Sys"], device=device, dtype=dtype,
                                                       frequency_sweep=frequency_sweep)
    polarization = _parse_polarization(data["Sys"], exp_data, device, dtype)
    if polarization is not None and polarization.initial_populations is not None:
        electron_dim = math.prod(int(2 * electron.spin + 1) for electron in sample.base_spin_system.electrons)
        if polarization.initial_populations.numel() not in (electron_dim, sample.spin_system_dim):
            raise ValueError("initState population length does not match the electron or full spin-system dimension")
    if _unsupported_excitation(exp_data):
        warnings.warn("Nondefault mwMode is not represented by the native serialization schema", UserWarning, stacklevel=2)
    return _EasySpinParsedData(sample=sample, experimental_parameters=exp_parameters, polarization=polarization)


def load_easyspin_serialized(filepath: tp.Union[str, pathlib.Path],
                             device: torch.device = torch.device("cpu"),
                             dtype: torch.dtype = torch.float32) -> serialization.SerializedMarsSession:
    """Load serialized data from an EasySpin-compatible MATLAB file.

    :param filepath: The file path to load data from.
    :param device: Torch device to place the tensors on.
    :param dtype: Torch data type for the tensors.
    :return: A SerializedMarsSession dataclass.
    """
    parsed_data = _parse_easyspin_core(filepath, device=device, dtype=dtype)
    return _serialized_session_from_parsed_data(parsed_data)


def _serialized_session_from_parsed_data(parsed_data: _EasySpinParsedData) -> serialization.SerializedMarsSession:
    """Convert imported sample and experimental parameters to the existing native session schema."""
    return serialization.SerializedMarsSession(
        sample=serialization.SerializedSample.from_mars_sample(parsed_data.sample),
        experimental_parameters=parsed_data.experimental_parameters,
        polarization=parsed_data.polarization
    )


def load_easyspin(filepath: tp.Union[str, pathlib.Path],
                  device: torch.device = torch.device("cpu"),
                  dtype: torch.dtype = torch.float32) -> serialization.MarsSession:
    """Load data from an EasySpin-compatible MATLAB file.

    :param filepath: The file path to load data from.
    :param device: Torch device to place the tensors on.
    :param dtype: Torch data type for the tensors.
    :return: A fully instantiated MarsSession.
    """
    parsed_data = _parse_easyspin_core(filepath, device=device, dtype=dtype, reconstruct=True)
    serialized_session = _serialized_session_from_parsed_data(parsed_data)
    return serialized_session.to_experiment(device=device, dtype=dtype)
