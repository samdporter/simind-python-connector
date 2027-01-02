"""Y-90 bremsstrahlung simulation with SIMIND's own ``y90.isd``."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from simind_python_connector.connectors.python_connector import SimindPythonConnector
from simind_python_connector.isd_calculator import calculate
from simind_python_connector.physics import configure_simind_spectrum, move_emission
from simind_python_connector.utils.simind_utils import validate_energy_windows


def configure_y90_simind(
    connector: SimindPythonConnector,
    *,
    source: np.ndarray,
    density: np.ndarray,
    voxel_size_mm: Union[float, Sequence[float]],
    activity_mbq: float,
    time_per_projection_s: float = 1.0,
    window_low_kev: Sequence[float] = (75.0,),
    window_high_kev: Sequence[float] = (225.0,),
    collimator: str = "ma-mlegp",
) -> None:
    """Set the phantom, activity, spectrum and energy windows for Y-90.

    ``source`` is the activity map and ``density`` is in g/cm^3, both
    ``(z, y, x)``. SIMIND supplies the photons. External bremsstrahlung is moved
    away from the decay; internal bremsstrahlung stays. Their full-spectrum
    yields set the source-map mixture, independently of the detector energy
    windows. The external component uses the spectrum-wide range CDF as an
    energy-averaged spatial approximation.
    """
    lower, _, _ = validate_energy_windows(
        window_low_kev, window_high_kev, [0] * len(window_low_kev)
    )
    if any(value <= 0 for value in lower):
        raise ValueError("energy-window lower bounds must be greater than zero")

    brems = calculate(
        "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
    )
    eb = brems.eb.yields_per_decay.sum()
    ib = brems.ib.yields_per_decay.sum()
    moved = move_emission(
        source, density, np.broadcast_to(voxel_size_mm, 3), brems.range_cdf
    )
    emission = (eb * moved + ib * source) / (eb + ib)
    connector.configure_voxel_phantom(
        emission, density, voxel_size_mm, mu_map_type="density"
    )
    connector.set_activity(
        activity_mbq * emission.sum() / np.sum(source), time_per_projection_s
    )
    configure_simind_spectrum(
        connector,
        "y90",
        window_low_kev=window_low_kev,
        window_high_kev=window_high_kev,
        collimator=collimator,
    )
