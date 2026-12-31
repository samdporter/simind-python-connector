"""
PyTomography/SIMIND adaptor.

This adaptor does not depend on SIRF/STIR objects for inputs or outputs.
It accepts torch tensors, configures SIMIND directly, executes the simulation,
and returns torch tensors for projection outputs.
"""

from __future__ import annotations

import math
import numbers
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from simind_python_connector.connectors.base import BaseConnector
from simind_python_connector.connectors.python_connector import (
    ConfigSource,
    ProjectionResult,
    RuntimeOperator,
    SimindPythonConnector,
)
from simind_python_connector.core.types import (
    DEFAULT_QUANTIZATION_SCALE,
    ScoringRoutine,
    ValidationError,
)
from simind_python_connector.utils.interfile import InterfileHeader
from simind_python_connector.utils.simind_utils import (
    validate_energy_window_prefix,
    validate_energy_windows,
)


try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency
    from pytomography.io.SPECT import simind as pytomo_simind
except ImportError:  # pragma: no cover - optional dependency
    pytomo_simind = None  # type: ignore[assignment]


PathLike = Union[str, os.PathLike[str]]


def _read_pytomography_projections(reader: Any, header_path: Path) -> torch.Tensor:
    if hasattr(reader, "get_projections"):
        return reader.get_projections(str(header_path)).to(dtype=torch.float32)
    projections, _, _ = reader.read_simind(str(header_path), energy_window=0)
    return projections.to(dtype=torch.float32)


class PyTomographySimindAdaptor(BaseConnector):
    """SIMIND adaptor that consumes and returns PyTomography-native tensors.

    Public tensor convention for this connector is object space ``(x, y, z)``.
    Internal SIMIND input files are written in SIMIND image order ``(z, y, x)``.
    Conversion also reverses axial slices to match PyTomography's SIMIND reader.
    """

    def __init__(
        self,
        config_source: ConfigSource,
        output_dir: PathLike,
        output_prefix: str = "output",
        photon_multiplier: int = 1,
        voxel_size_mm: float = 4.0,
        quantization_scale: float = DEFAULT_QUANTIZATION_SCALE,
        scoring_routine: Optional[Union[ScoringRoutine, int]] = None,
        mu_map_type: str = "attenuation",
        mu_map_energy_kev: Optional[float] = None,
        simind_version: Optional[int] = None,
        target_photons_per_projection: Optional[int] = None,
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTomographySimindAdaptor requires torch to be installed "
                "(and typically pytomography in your environment)."
            )

        # bool satisfies isinstance(..., int) and would silently become a code.
        if isinstance(scoring_routine, (bool, np.bool_)):
            raise ValueError(
                f"scoring_routine must not be a boolean, got {scoring_routine!r}"
            )
        if target_photons_per_projection is not None and photon_multiplier != 1:
            raise ValueError(
                "Cannot specify both photon_multiplier != 1 and "
                "target_photons_per_projection"
            )

        self.python_connector = SimindPythonConnector(
            config_source=config_source,
            output_dir=output_dir,
            output_prefix=output_prefix,
            quantization_scale=quantization_scale,
            simind_version=simind_version,
            target_photons_per_projection=target_photons_per_projection,
        )
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_prefix = output_prefix
        if isinstance(voxel_size_mm, (bool, np.bool_)):
            raise ValueError("voxel_size_mm must be > 0 and finite")
        try:
            self.voxel_size_mm = float(voxel_size_mm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("voxel_size_mm must be > 0 and finite") from exc
        if not math.isfinite(self.voxel_size_mm) or self.voxel_size_mm <= 0:
            raise ValueError("voxel_size_mm must be > 0 and finite")

        self._scoring_routine = (
            ScoringRoutine(int(scoring_routine))
            if isinstance(scoring_routine, numbers.Integral)
            else scoring_routine
        )
        self._mu_map_type = mu_map_type
        self._mu_map_energy_kev = mu_map_energy_kev

        self._source: Optional[torch.Tensor] = None
        self._mu_map: Optional[torch.Tensor] = None
        self._energy_windows: Optional[tuple[list[float], list[float], list[int]]] = (
            None
        )
        self._outputs: Optional[dict[str, torch.Tensor]] = None
        self._output_metadata: Optional[dict[str, Mapping[str, str]]] = None
        self._output_header_paths: Optional[dict[str, Path]] = None

        self.add_runtime_switch("NN", photon_multiplier)

    def set_source(self, source: torch.Tensor) -> None:
        self._source = self._validate_tensor(source, name="source")

    def set_mu_map(self, mu_map: torch.Tensor) -> None:
        self._mu_map = self._validate_tensor(mu_map, name="mu_map")

    def set_energy_windows(
        self,
        lower_bounds: Union[float, list[float]],
        upper_bounds: Union[float, list[float]],
        scatter_orders: Union[int, list[int]],
    ) -> None:
        validate_energy_window_prefix(self.python_connector.output_prefix)
        self._energy_windows = validate_energy_windows(
            lower_bounds, upper_bounds, scatter_orders
        )

    def clear_energy_windows(self) -> None:
        """Clear configured energy windows and their connector-owned selection."""
        self._energy_windows = None
        self.python_connector.clear_energy_windows()

    def get_scoring_routine(self) -> ScoringRoutine:
        """Return the scoring routine run() will use for voxel inputs."""
        if self._scoring_routine is not None:
            return self._scoring_routine
        return self.python_connector.get_scoring_routine()

    def add_config_value(self, index: int, value: Any) -> None:
        self.python_connector.add_config_value(index, value)

    def add_runtime_switch(self, switch: str, value: Any) -> None:
        self.python_connector.add_runtime_switch(switch, value)

    def set_mpi(
        self, processes: Optional[int], split_projections: bool = False
    ) -> None:
        self.python_connector.set_mpi(processes, split_projections)

    def set_activity(
        self, activity_mbq: float, time_per_projection_s: float = 1.0
    ) -> None:
        self.python_connector.set_activity(activity_mbq, time_per_projection_s)

    def run(
        self,
        runtime_operator: Optional[RuntimeOperator] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        # Clear all output caches up front so failed reruns cannot leak
        # results from a previous successful run.
        self._outputs = None
        self._output_metadata = None
        self._output_header_paths = None
        # Reject an invalid runtime operator, or an orbit that configure_voxel_
        # phantom or set_energy_windows would overwrite, before either writes
        # over an earlier run's inputs.
        if self._energy_windows is not None:
            validate_energy_window_prefix(self.output_prefix)
        write_paths: tuple[Path, ...] = (
            self.output_dir / f"{self.output_prefix}_src.smi",
            self.output_dir / f"{self.output_prefix}_dns.dmi",
        )
        if self._energy_windows is not None:
            write_paths = (*write_paths, self.output_dir / f"{self.output_prefix}.win")
        run_switches_holder = self.python_connector._validate_runtime_operator(
            runtime_operator, write_paths=write_paths
        )
        routine = (
            self._scoring_routine
            if self._scoring_routine is not None
            else self.python_connector._config_scoring_routine()
        )
        require_windows = (
            routine is ScoringRoutine.SCATTWIN
            and not run_switches_holder.switches.get("FW")
        )
        self._validate_inputs(require_energy_windows=require_windows)
        assert self._source is not None  # for type checkers
        assert self._mu_map is not None

        source_zyx = self.to_simind_image_axes(self._source).numpy()
        mu_map_zyx = self.to_simind_image_axes(self._mu_map).numpy()
        self.python_connector.configure_voxel_phantom(
            source=source_zyx,
            mu_map=mu_map_zyx,
            voxel_size_mm=self.voxel_size_mm,
            scoring_routine=self._scoring_routine,
            mu_map_type=self._mu_map_type,
            mu_map_energy_kev=self._mu_map_energy_kev,
        )
        if self._energy_windows is not None:
            self.python_connector.set_energy_windows(*self._energy_windows)

        raw_outputs = self.python_connector.run(
            runtime_operator=runtime_operator, timeout=timeout
        )
        outputs: dict[str, torch.Tensor] = {}
        metadata: dict[str, Mapping[str, str]] = {}
        header_paths: dict[str, Path] = {}

        for key, value in raw_outputs.items():
            header_name = (
                f"{self.output_prefix}.h00"
                if key == self.output_prefix
                else f"{self.output_prefix}_{key}.h00"
            )
            header_path = self.output_dir / header_name
            if not header_path.exists():
                template = self._simind_header_template(key, value)
                if template is not None:
                    header = InterfileHeader.from_file(template)
                    header.set("!name of data file", Path(value.data_path).name)
                    header.write(header_path)
            if pytomo_simind is not None and header_path.exists():
                projection = _read_pytomography_projections(pytomo_simind, header_path)
            else:
                # Match get_projections: (view, axial, bin) -> (view, bin, axial)
                # with the axial direction reversed.
                projection = torch.from_numpy(
                    np.ascontiguousarray(
                        np.swapaxes(value.projection[:, ::-1, :], 1, 2),
                        dtype=np.float32,
                    )
                )
                # Fall back to converter-generated .hs header for metadata access.
                header_path = value.header_path

            outputs[key] = projection
            metadata[key] = value.metadata
            header_paths[key] = Path(header_path).resolve()

        self._outputs = outputs
        self._output_metadata = metadata
        self._output_header_paths = header_paths
        return outputs

    def get_outputs(self) -> Dict[str, torch.Tensor]:
        if self._outputs is None:
            raise RuntimeError("Run the connector first to produce outputs")
        return self._outputs

    def get_output_metadata(self, key: str) -> Mapping[str, str]:
        if self._output_metadata is None:
            raise RuntimeError("Run the connector first to produce outputs")
        if key not in self._output_metadata:
            available = ", ".join(sorted(self._output_metadata))
            raise KeyError(f"Unknown output key {key!r}. Available: {available}")
        return self._output_metadata[key]

    def get_output_header_path(self, key: str) -> Path:
        if self._output_header_paths is None:
            raise RuntimeError("Run the connector first to produce outputs")
        if key not in self._output_header_paths:
            available = ", ".join(sorted(self._output_header_paths))
            raise KeyError(f"Unknown output key {key!r}. Available: {available}")
        return self._output_header_paths[key]

    def get_total_output(self, window: int = 1) -> torch.Tensor:
        return self._get_component("tot", window)

    def get_scatter_output(self, window: int = 1) -> torch.Tensor:
        return self._get_component("sca", window)

    def get_primary_output(self, window: int = 1) -> torch.Tensor:
        return self._get_component("pri", window)

    def get_air_output(self, window: int = 1) -> torch.Tensor:
        return self._get_component("air", window)

    def get_config(self):
        return self.python_connector.get_config()

    def _get_component(self, prefix: str, window: int) -> torch.Tensor:
        outputs = self.get_outputs()
        key = f"{prefix}_w{window}"
        if key not in outputs:
            available = ", ".join(sorted(outputs))
            raise KeyError(f"Output {key!r} not available. Available: {available}")
        return outputs[key]

    def _simind_header_template(
        self, key: str, value: ProjectionResult
    ) -> Optional[Path]:
        """SIMIND's own header for an output SIMIND wrote no ``{prefix}_{key}.h00`` for.

        The converted ``.hs`` carries STIR's start angle (SIMIND's + 180), which
        PyTomography's reader would take as SIMIND's.
        """
        data_path = Path(value.data_path)
        if "derived" in value.metadata:
            window = key.rsplit("_", 1)[1]
            return self.output_dir / f"{self.output_prefix}_tot_{window}.h00"
        if re.fullmatch(r"\.b\d{2}", data_path.suffix):
            # PENETRATE: v9 writes a .hNN per component, v8 one shared .h00.
            numbered = data_path.with_suffix(f".h{data_path.suffix[2:]}")
            return numbered if numbered.is_file() else data_path.with_suffix(".h00")
        return None

    def _validate_inputs(self, *, require_energy_windows: bool = True) -> None:
        if self._source is None or self._mu_map is None:
            raise ValidationError("Both source and mu_map tensors must be set")
        if self._source.shape != self._mu_map.shape:
            raise ValidationError("source and mu_map must have identical tensor shapes")
        if require_energy_windows and self._energy_windows is None:
            raise ValidationError("At least one energy window must be configured")

    @staticmethod
    def _validate_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.ndim != 3:
            raise ValueError(
                f"{name} must be a 3D tensor with shape (x, y, z); "
                f"got {tuple(value.shape)}"
            )
        return value.detach().cpu().to(dtype=torch.float32).contiguous()

    @staticmethod
    def from_simind_image_axes(value: torch.Tensor) -> torch.Tensor:
        """Convert SIMIND ``(z, y, x)`` to PyTomography ``(x, y, z)``, reversing z."""
        if value.ndim != 3:
            raise ValueError(
                "Expected 3D tensor for axis conversion, "
                f"got shape {tuple(value.shape)}"
            )
        # SIMIND's first slice is at the positive end of the axial direction.
        # Match pytomography.io.SPECT.simind.get_attenuation_map (mu format).
        return value.permute(2, 1, 0).flip(2).contiguous().to(dtype=torch.float32)

    @staticmethod
    def to_simind_image_axes(value: torch.Tensor) -> torch.Tensor:
        """Convert PyTomography ``(x, y, z)`` to SIMIND ``(z, y, x)``, reversing z."""
        if value.ndim != 3:
            raise ValueError(
                "Expected 3D tensor for axis conversion, "
                f"got shape {tuple(value.shape)}"
            )
        return value.flip(2).permute(2, 1, 0).contiguous().to(dtype=torch.float32)


__all__ = ["PyTomographySimindAdaptor", "RuntimeOperator"]
