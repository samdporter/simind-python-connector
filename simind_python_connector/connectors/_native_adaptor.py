"""Shared implementation of the SIRF and STIR adaptors."""

from __future__ import annotations

import numbers
from abc import abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from simind_python_connector.connectors._simind_materials import (
    find_simind_settings_dir,
    resolve_material_model,
)
from simind_python_connector.connectors.base import BaseConnector
from simind_python_connector.connectors.python_connector import (
    _ZUB_TABLE,
    ConfigSource,
    RuntimeOperator,
    SimindPythonConnector,
)
from simind_python_connector.converters.attenuation import get_attenuation_coefficient
from simind_python_connector.core.config import SimulationConfig
from simind_python_connector.core.types import (
    DEFAULT_QUANTIZATION_SCALE,
    PenetrateOutputType,
    ScoringRoutine,
    SimulationError,
)
from simind_python_connector.phantoms import (
    AnalyticPhantom,
    LibraryPhantom,
    MultipleInserts,
    VoxelPhantom,
    voxelise,
)
from simind_python_connector.utils import get_array
from simind_python_connector.utils.interfile import (
    InterfileHeader,
    ProjectionGeometry,
    check_geometry_match,
    load_interfile_array,
    read_header,
    read_projection_geometry,
    read_simind_density_image,
    write_in_template_geometry,
)


# The SIMIND indices configure_acquisition sets from a template.
_TEMPLATE_INDICES = (12, 28, 29, 30, 41, 76, 77)


class _NativeSimindAdaptor(BaseConnector):
    """Adaptor taking and returning backend-native image and projection objects."""

    def __init__(
        self,
        config_source: ConfigSource,
        output_dir: str,
        output_prefix: str = "output",
        photon_multiplier: int = 1,
        quantization_scale: float = DEFAULT_QUANTIZATION_SCALE,
        scoring_routine: Optional[Union[ScoringRoutine, int]] = None,
        mu_map_type: str = "attenuation",
        mu_map_energy_kev: Optional[float] = None,
        simind_version: Optional[int] = None,
        target_photons_per_projection: Optional[int] = None,
    ) -> None:
        self._require_backend()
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
        self._scoring_routine = (
            ScoringRoutine(int(scoring_routine))
            if isinstance(scoring_routine, numbers.Integral)
            else scoring_routine
        )
        self._mu_map_type = mu_map_type
        self._mu_map_energy_kev = mu_map_energy_kev
        self._source: Any = None
        self._mu_map: Any = None
        self._phantom: Any = None
        self._pending_spectrum_windows: Optional[
            tuple[list[float], list[float], list[int], bool]
        ] = None
        self._time_per_projection_s = 1.0
        self._outputs: Optional[dict[str, Any]] = None
        self._last_run_material_switches: Optional[dict[str, Any]] = None
        self._last_run_material_model = None
        self._last_run_settings_dir: Optional[Path] = None
        self._last_run_settings_error: Optional[str] = None
        self._last_run_flag11: Optional[bool] = None
        self._last_run_energy_kev: Optional[float] = None
        self._template_header: Optional[InterfileHeader] = None
        self._template_geometry: Optional[ProjectionGeometry] = None
        self._template_values: dict[int, float] = {}

        self.add_runtime_switch("NN", photon_multiplier)

    @abstractmethod
    def _require_backend(self) -> None:
        """Raise ImportError when the backend package is not installed."""

    @abstractmethod
    def _load_output(self, header_path: Path) -> Any:
        """Load one projection header as a native backend object."""

    @abstractmethod
    def _voxel_sizes_mm(self, image: Any) -> tuple[float, float, float]:
        """Return the image voxel sizes in mm, in (z, y, x) order."""

    @abstractmethod
    def _origin_mm(self, image: Any) -> tuple[float, float, float]:
        """Return the image origin in mm, in (z, y, x) order."""

    @abstractmethod
    def _image_like(self, template: Any, array: np.ndarray) -> Any:
        """Return a native image with template's geometry holding array (z, y, x)."""

    def _build_image(self, array: np.ndarray, voxel_sizes_mm: tuple) -> Any:
        """Return a native image on its own grid, with voxel sizes in (z, y, x)."""
        from simind_python_connector.builders import STIRSPECTImageDataBuilder

        nz, ny, nx = array.shape
        builder = STIRSPECTImageDataBuilder(
            {
                "!matrix size [1]": str(nx),
                "!matrix size [2]": str(ny),
                "!matrix size [3]": str(nz),
                "scaling factor (mm/pixel) [1]": str(voxel_sizes_mm[2]),
                "scaling factor (mm/pixel) [2]": str(voxel_sizes_mm[1]),
                "scaling factor (mm/pixel) [3]": str(voxel_sizes_mm[0]),
            },
            backend=self._backend,
        )
        builder.set_pixel_array(array.astype(np.float32))
        return builder.build()

    def set_source(self, source: Any) -> None:
        self._source = source

    def set_mu_map(self, mu_map: Any) -> None:
        self._mu_map = mu_map

    def set_phantom(self, phantom: Any, *, time_per_projection_s: float = 1.0) -> None:
        """Simulate an AnalyticPhantom, LibraryPhantom or VoxelPhantom.

        An alternative to set_source/set_mu_map; time_per_projection_s is
        used for VoxelPhantom (known activity, Index 25).
        The scoring routine comes from the configuration (Index 84) for
        analytic and library phantoms.
        """
        self._apply_pending_spectrum_windows(phantom)
        self._phantom = phantom
        self._time_per_projection_s = time_per_projection_s
        self._outputs = None
        self._clear_last_run_material_state()

    def get_ground_truth(
        self, image_template: Any, *, energy_kev: Optional[float] = None
    ) -> tuple[Any, Any]:
        """Return (activity, mu) native images.

        ``mu`` is in cm^-1 at ``energy_kev`` (default ``abs(Index 1)``). In
        isotope/.isd mode, Index 1 can be a placeholder such as -1; pass
        ``energy_kev`` to select the energy for the ground-truth attenuation.

        VoxelPhantom and AnalyticPhantom give images on image_template's grid.
        A LibraryPhantom gives (None, mu) on SIMIND's own density grid, after
        run(); its activity ground truth is not available.
        """
        if self._phantom is None:
            raise RuntimeError(
                "get_ground_truth needs a phantom set with set_phantom()"
            )
        if isinstance(self._phantom, LibraryPhantom) and self._outputs is None:
            raise RuntimeError(
                "Run the adaptor first: library phantom ground truth comes from "
                "SIMIND's aligned phantom map"
            )
        flag11 = (
            self._last_run_flag11
            if self._outputs is not None and self._last_run_flag11 is not None
            else self.get_config().get_flag(11)
        )
        model = (
            self._ground_truth_material_model()[0]
            if flag11 or isinstance(self._phantom, LibraryPhantom)
            else None
        )

        if isinstance(self._phantom, LibraryPhantom):
            connector = self.python_connector
            header = connector.output_dir / f"{connector.output_prefix}.hct"
            if not header.is_file():
                raise RuntimeError(
                    "SIMIND wrote no aligned density; it only does so with "
                    "Flag 11 (phantom interactions) on"
                )
            if model.aligned_map_mode == 3:
                aligned = load_interfile_array(header)
                if energy_kev is not None:
                    requested_energy = self._ground_truth_energy(energy_kev)
                    configured_energy = self._ground_truth_energy(
                        self._last_run_energy_kev
                        if self._last_run_energy_kev is not None
                        else self.get_config().get_value("photon_energy")
                    )
                    if not np.isclose(
                        requested_energy, configured_energy, rtol=0, atol=1e-6
                    ):
                        raise ValueError(
                            "SIMIND's aligned map mode 3 contains direct attenuation "
                            "at the run energy; it cannot be converted to a different "
                            "energy. Use aligned map mode 1 to recompute from density."
                        )
                mu = aligned.array.astype(np.float32, copy=False)
                if not flag11:
                    mu = np.zeros_like(mu)
                header_values = InterfileHeader.from_file(header).as_dict()
                voxel_sizes = tuple(
                    float(header_values[f"scaling factor (mm/pixel) [{axis}]"])
                    for axis in (3, 2, 1)
                )
                return None, self._build_image(mu, voxel_sizes)
            if model.aligned_map_mode != 1:
                raise ValueError(
                    "get_ground_truth for LibraryPhantom supports SIMIND aligned-map "
                    "field 22 modes 1 (density) and 3 (direct attenuation); "
                    f"configured mode is {model.aligned_map_mode}"
                )
            density, voxel_sizes = read_simind_density_image(header)
            mu = (
                self._attenuation_from_density(
                    density, model, self._ground_truth_energy(energy_kev)
                )
                if flag11
                else np.zeros_like(density)
            )
            return None, self._build_image(mu, voxel_sizes)

        shape = tuple(np.asarray(get_array(image_template)).shape)
        voxel_sizes = self._voxel_sizes_mm(image_template)
        if isinstance(self._phantom, VoxelPhantom):
            if shape != self._phantom.activity_mbq.shape or not np.allclose(
                voxel_sizes, self._phantom.voxel_size_mm, atol=1e-3
            ):
                raise ValueError(
                    f"The phantom grid {self._phantom.activity_mbq.shape} at "
                    f"{self._phantom.voxel_size_mm} mm differs from the template "
                    f"grid {shape} at {voxel_sizes} mm"
                )
            activity = self._phantom.activity_mbq
            density = (
                np.clip(
                    np.rint(self._phantom.density_g_cm3.astype(np.float64) * 1000.0),
                    0,
                    np.iinfo(np.int16).max,
                )
                .astype(np.uint16)
                .astype(np.float32)
                / 1000.0
            )
            mu = (
                self._attenuation_from_density(
                    density, model, self._ground_truth_energy(energy_kev)
                )
                if flag11
                else np.zeros_like(density)
            )
        else:
            activity, attenuator = voxelise(self._phantom, shape, voxel_sizes)
            if not flag11 or attenuator is None:
                mu = np.zeros(shape, dtype=np.float32)
            else:
                energy = self._ground_truth_energy(energy_kev)
                mu = (
                    attenuator
                    * model.main9.reference_density_g_cm3
                    * model.main9.mass_attenuation(energy)
                )
        return (
            self._image_like(image_template, np.asarray(activity, dtype=np.float32)),
            self._image_like(image_template, np.asarray(mu, dtype=np.float32)),
        )

    def _ground_truth_material_model(self):
        """Resolve material switches from the latest successful run, if any."""
        if self._outputs is not None and self._last_run_settings_error is not None:
            raise RuntimeError(self._last_run_settings_error)
        if self._outputs is not None and self._last_run_material_model is not None:
            return self._last_run_material_model, self._last_run_material_switches or {}
        switches = self.python_connector.runtime_switches
        return (
            resolve_material_model(
                self.python_connector.config,
                switches,
                self.python_connector.executor,
                working_dir=self.python_connector.output_dir,
            ),
            switches,
        )

    def _ground_truth_energy(self, energy_kev: Optional[float]) -> float:
        energy = (
            abs(
                float(
                    self._last_run_energy_kev
                    if self._outputs is not None
                    and self._last_run_energy_kev is not None
                    else self.get_config().get_value("photon_energy")
                )
            )
            if energy_kev is None
            else energy_kev
        )
        # Trigger the shared finite/positive validation without changing tables.
        get_attenuation_coefficient("water", energy)
        if energy_kev is None and energy < 10:
            self.python_connector.logger.warning(
                "get_ground_truth is using abs(Index 1) = %.3g keV; in "
                "isotope/.isd mode this may be a placeholder. Pass "
                "energy_kev to select the attenuation energy.",
                energy,
            )
        return float(energy)

    @staticmethod
    def _attenuation_from_density(
        density: np.ndarray, model, energy: float
    ) -> np.ndarray:
        """Apply SIMIND's strict density threshold to a quantized density map."""
        main9 = model.main9.mass_attenuation(energy)
        main10 = model.main10.mass_attenuation(energy)
        selected_mass_mu = np.where(
            density > model.density_threshold_g_cm3, main10, main9
        )
        return (density * selected_mass_mu).astype(np.float32)

    def _clear_last_run_material_state(self) -> None:
        self._last_run_material_switches = None
        self._last_run_material_model = None
        self._last_run_settings_dir = None
        self._last_run_settings_error = None
        self._last_run_flag11 = None
        self._last_run_energy_kev = None

    def _save_last_run_material_state(self, switches: dict[str, Any]) -> None:
        self._last_run_material_switches = dict(switches)
        self._last_run_flag11 = bool(self.python_connector.config.get_flag(11))
        try:
            self._last_run_settings_dir = find_simind_settings_dir(
                self.python_connector.executor, self.python_connector.output_dir
            )
            self._last_run_material_model = resolve_material_model(
                self.python_connector.config,
                switches,
                self.python_connector.executor,
                working_dir=self.python_connector.output_dir,
                settings_dir=self._last_run_settings_dir,
            )
            self._last_run_energy_kev = float(
                self.python_connector.config.get_value("photon_energy")
            )
        except FileNotFoundError as exc:
            self._last_run_settings_error = str(exc)
        except (ValueError, OSError) as exc:
            self._last_run_settings_error = (
                f"Could not resolve SIMIND materials from the successful run: {exc}"
            )

    def set_template(self, template: Any) -> None:
        """Simulate in the geometry of a measured acquisition.

        template is a backend projection object or a path to its .hs header.
        Outputs are then returned in exactly that geometry. Projection
        settings changed afterwards (add_config_value) win, except for a
        non-circular template: its per-view radii are stored and written to an
        acquisition orbit file that overrides Index 12, and changing Index 12
        does not clear them. To switch to a circular orbit, replace the
        acquisition with a circular configure_acquisition() geometry or a
        circular set_template().

        A changed tracked setting makes run() warn and return raw converted
        SIMIND headers without copying or checking them against the template.
        That happens even when the edit (Index 12) has no effect because the
        stored orbit still overrides it.
        """
        # Both are parsed before either is stored, so a rejected replacement
        # leaves the previous template usable.
        header = read_header(template)
        geometry = read_projection_geometry(header)
        self.python_connector.configure_acquisition(geometry)
        self._template_header = header
        self._template_geometry = geometry
        config = self.python_connector.get_config()
        self._template_values = {
            index: config.get_value(index) for index in _TEMPLATE_INDICES
        }

    def set_energy_windows(
        self,
        lower_bounds: Union[float, list[float]],
        upper_bounds: Union[float, list[float]],
        scatter_orders: Union[int, list[int]],
    ) -> None:
        self.python_connector.set_energy_windows(
            lower_bounds, upper_bounds, scatter_orders
        )
        self._pending_spectrum_windows = None

    def clear_energy_windows(self) -> None:
        """Stop selecting a window file previously written by this adaptor."""
        self.python_connector.clear_energy_windows()
        self._pending_spectrum_windows = None

    def _defer_spectrum_windows(
        self,
        lower_bounds: list[float],
        upper_bounds: list[float],
        scatter_orders: list[int],
        scatter_orders_were_set: bool,
    ) -> None:
        """Save window settings until the effective routine is unambiguous."""
        self.python_connector.clear_energy_windows()
        self._pending_spectrum_windows = (
            list(lower_bounds),
            list(upper_bounds),
            list(scatter_orders),
            scatter_orders_were_set,
        )

    def _spectrum_window_routine_is_ambiguous(self) -> bool:
        """Whether a future analytic/library phantom can change the routine."""
        configured_routine = self.python_connector.get_scoring_routine()
        return (
            self._phantom is None
            and self._source is None
            and self._mu_map is None
            and self._scoring_routine is not None
            and self._scoring_routine is not configured_routine
        )

    def _apply_pending_spectrum_windows(self, phantom: Any) -> None:
        """Apply deferred spectrum windows after the input kind is known."""
        if self._pending_spectrum_windows is None:
            return
        lower, upper, orders, orders_were_set = self._pending_spectrum_windows
        routine = (
            self._scoring_routine
            if phantom is None or isinstance(phantom, VoxelPhantom)
            else self.python_connector.get_scoring_routine()
        )
        if routine is ScoringRoutine.PENETRATE:
            if len(lower) != 1:
                raise ValueError("PENETRATE supports a single energy window")
            if orders_were_set:
                raise ValueError("scatter_orders cannot be set with PENETRATE")
            self.python_connector.clear_energy_windows()
            self.python_connector.add_config_value(20, upper[0])
            self.python_connector.add_config_value(21, lower[0])
        elif routine is ScoringRoutine.DUMMY:
            self.python_connector.clear_energy_windows()
            self.python_connector.add_config_value(20, max(upper))
            self.python_connector.add_config_value(21, min(lower))
        else:
            self.set_energy_windows(lower, upper, orders)
        self._pending_spectrum_windows = None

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

    def _input_write_paths(self) -> tuple[Path, ...]:
        """Files the configured phantom's branch will write before execution."""
        output_dir = self.python_connector.output_dir
        prefix = self.python_connector.output_prefix
        if self._phantom is None or isinstance(self._phantom, VoxelPhantom):
            return (
                output_dir / f"{prefix}_src.smi",
                output_dir / f"{prefix}_dns.dmi",
            )
        if isinstance(self._phantom, LibraryPhantom):
            return (output_dir / _ZUB_TABLE,)
        if isinstance(self._phantom, AnalyticPhantom) and isinstance(
            self._phantom.source, MultipleInserts
        ):
            return (output_dir / f"{prefix}.inp",)
        return ()

    def run(
        self,
        runtime_operator: Optional[RuntimeOperator] = None,
        *,
        timeout: Optional[float] = None,
        rotate_views: bool = False,
    ) -> dict[str, Any]:
        # Drop cached outputs before validation so a failed rerun can never
        # expose results from a previous successful run.
        self._outputs = None
        self._clear_last_run_material_state()
        # Reject an invalid runtime operator, or an orbit that configure_phantom
        # would overwrite, before it writes any source/density map over an
        # earlier run's inputs.
        run_switches = self.python_connector._validate_runtime_operator(
            runtime_operator, write_paths=self._input_write_paths()
        )
        if self._phantom is not None:
            if self._source is not None or self._mu_map is not None:
                raise ValueError(
                    "Set either a phantom (set_phantom) or a source and mu_map, "
                    "not both"
                )
            self.python_connector.configure_phantom(
                self._phantom,
                time_per_projection_s=self._time_per_projection_s,
                scoring_routine=(
                    self._scoring_routine
                    if isinstance(self._phantom, VoxelPhantom)
                    else None
                ),
            )
        else:
            self._validate_inputs()
            self._apply_pending_spectrum_windows(None)
            source_arr = np.asarray(get_array(self._source), dtype=np.float32)
            mu_arr = np.asarray(get_array(self._mu_map), dtype=np.float32)
            self.python_connector.configure_voxel_phantom(
                source=source_arr,
                mu_map=mu_arr,
                voxel_size_mm=self._voxel_sizes_mm(self._source),
                scoring_routine=self._scoring_routine,
                mu_map_type=self._mu_map_type,
                mu_map_energy_kev=self._mu_map_energy_kev,
            )
        config = self.python_connector.get_config()
        template_overridden = self._template_geometry is not None and any(
            config.get_value(index) != value
            for index, value in self._template_values.items()
        )
        options = {"rotate_views": True} if rotate_views else {}
        raw_outputs = self.python_connector.run(
            runtime_operator=runtime_operator, timeout=timeout, **options
        )
        if template_overridden:
            self.python_connector.logger.warning(
                "Projection settings were changed after set_template; the outputs "
                "are in SIMIND's geometry, not the template's"
            )
        if self._template_geometry is None or template_overridden:
            self._outputs = {
                key: self._load_output(result.header_path)
                for key, result in raw_outputs.items()
            }
            self._save_last_run_material_state(run_switches.switches)
            return self._outputs

        first = next(iter(raw_outputs.values()))
        produced = read_projection_geometry(
            InterfileHeader.from_file(first.header_path)
        )
        differences = check_geometry_match(produced, self._template_geometry)
        if differences:
            raise SimulationError(
                "SIMIND output geometry differs from the template: "
                + "; ".join(differences)
            )
        prefix = self.python_connector.output_prefix
        outputs = {}
        for key, result in raw_outputs.items():
            path = result.header_path.with_name(f"{prefix}_{key}_tmpl.hs")
            write_in_template_geometry(result.projection, self._template_header, path)
            outputs[key] = self._load_output(path)
        self._outputs = outputs
        self._save_last_run_material_state(run_switches.switches)
        return self._outputs

    def get_outputs(self) -> Dict[str, Any]:
        if self._outputs is None:
            raise RuntimeError("Run the adaptor first to produce outputs.")
        return self._outputs

    def get_total_output(self, window: int = 1) -> Any:
        return self._get_component("tot", window)

    def get_scatter_output(self, window: int = 1) -> Any:
        return self._get_component("sca", window)

    def get_primary_output(self, window: int = 1) -> Any:
        return self._get_component("pri", window)

    def get_air_output(self, window: int = 1) -> Any:
        return self._get_component("air", window)

    def get_penetrate_output(self, component: Union[PenetrateOutputType, str]) -> Any:
        outputs = self.get_outputs()
        key = (
            component.slug if isinstance(component, PenetrateOutputType) else component
        )
        if key not in outputs:
            available = ", ".join(sorted(outputs))
            raise KeyError(f"Output {key!r} not available. Available: {available}")
        return outputs[key]

    def list_available_outputs(self) -> list[str]:
        return sorted(self.get_outputs().keys())

    def get_scoring_routine(self) -> ScoringRoutine:
        """The scoring routine run() uses for the current inputs.

        A VoxelPhantom or source/mu-map inputs run with the scoring_routine
        passed to the constructor when one was supplied; an analytic or
        library phantom always runs with the configuration's Index 84, so the
        constructor's value is ignored for them.
        """
        if self._scoring_routine is not None and (
            self._phantom is None or isinstance(self._phantom, VoxelPhantom)
        ):
            return self._scoring_routine
        return self.python_connector._config_scoring_routine()

    def get_config(self) -> SimulationConfig:
        return self.python_connector.get_config()

    def _get_component(self, prefix: str, window: int) -> Any:
        outputs = self.get_outputs()
        key = f"{prefix}_w{window}"
        if key not in outputs:
            available = ", ".join(sorted(outputs))
            raise KeyError(f"Output {key!r} not available. Available: {available}")
        return outputs[key]

    def _validate_inputs(self) -> None:
        if self._source is None or self._mu_map is None:
            raise ValueError("Both source and mu_map must be set before run().")

        source_shape = np.asarray(get_array(self._source)).shape
        mu_shape = np.asarray(get_array(self._mu_map)).shape
        if source_shape != mu_shape:
            raise ValueError(
                f"source and mu_map must have matching shapes, got "
                f"{source_shape} and {mu_shape}"
            )

        source_sizes = np.asarray(self._voxel_sizes_mm(self._source), dtype=float)
        mu_sizes = np.asarray(self._voxel_sizes_mm(self._mu_map), dtype=float)
        for name, sizes in (("source", source_sizes), ("mu_map", mu_sizes)):
            if (
                sizes.shape != (3,)
                or not np.isfinite(sizes).all()
                or (sizes <= 0).any()
            ):
                raise ValueError(
                    f"{name} voxel sizes must be three finite positive values, "
                    f"got {tuple(sizes)} mm"
                )
        if not np.allclose(source_sizes, mu_sizes, atol=1e-3, rtol=0):
            raise ValueError(
                f"source and mu_map voxel sizes differ: {tuple(source_sizes)} "
                f"vs {tuple(mu_sizes)} mm"
            )

        source_origin = np.asarray(self._origin_mm(self._source), dtype=float)
        mu_origin = np.asarray(self._origin_mm(self._mu_map), dtype=float)
        # rtol=0 makes atol=1e-3 mm the whole tolerance, like the size checks.
        if not np.allclose(source_origin, mu_origin, atol=1e-3, rtol=0):
            raise ValueError(
                f"source and mu_map origins differ: {tuple(source_origin)} vs "
                f"{tuple(mu_origin)} mm"
            )

        source_direction = self._direction_matrix(self._source)
        mu_direction = self._direction_matrix(self._mu_map)
        if (
            source_direction is not None
            and mu_direction is not None
            and not np.allclose(source_direction, mu_direction, atol=1e-6, rtol=0)
        ):
            raise ValueError("source and mu_map direction matrices differ")

    @staticmethod
    def _direction_matrix(image: Any) -> Optional[np.ndarray]:
        geometry_getter = getattr(image, "get_geometrical_info", None)
        if geometry_getter is None:
            return None
        geometry = geometry_getter()
        matrix_getter = getattr(geometry, "get_direction_matrix", None)
        if matrix_getter is None:
            return None
        matrix = np.asarray(matrix_getter(), dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("image direction matrix must contain finite values")
        return matrix
