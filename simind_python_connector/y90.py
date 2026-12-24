"""Y-90 bremsstrahlung simulation with SIMIND's own ``y90.isd``."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from simind_python_connector.connectors.python_connector import SimindPythonConnector
from simind_python_connector.isd_calculator import calculate
from simind_python_connector.physics import configure_simind_spectrum, move_emission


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
    away from the decay; internal bremsstrahlung stays. Their ratio is the average
    over the energy windows.
    """
    brems = calculate(
        "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
    )
    energies = brems.eb.energies_kev
    window = (energies > min(window_low_kev) - 10) & (energies < max(window_high_kev))
    eb = brems.eb.yields_per_decay[window].sum()
    ib = brems.ib.yields_per_decay[window].sum()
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
