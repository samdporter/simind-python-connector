"""Reconstruction with SIMIND corrections (optional).

The core package never imports this subpackage. The CIL driver (recon.cil)
and the SIRF OSEM loop (recon.osem) need those packages and are imported
explicitly.
"""

from simind_python_connector.recon.corrections import (
    CorrectionModel,
    ResidualCorrection,
    ScatterCorrection,
    smooth_projection_array,
)
from simind_python_connector.recon.diagnostics import (
    effective_objective,
    poisson_nll,
)
from simind_python_connector.recon.projector import (
    SPECTUB_MIRRORS_X,
    SimindComponent,
    SimindProjector,
    measured_normaliser,
    reference_normaliser,
    spectub_attenuation_array,
)
from simind_python_connector.recon.updates import (
    AdditiveUpdater,
    UpdateRecord,
    UpdateSchedule,
)


__all__ = [
    "SPECTUB_MIRRORS_X",
    "AdditiveUpdater",
    "CorrectionModel",
    "ResidualCorrection",
    "ScatterCorrection",
    "SimindComponent",
    "SimindProjector",
    "UpdateRecord",
    "UpdateSchedule",
    "effective_objective",
    "measured_normaliser",
    "poisson_nll",
    "reference_normaliser",
    "smooth_projection_array",
    "spectub_attenuation_array",
]
