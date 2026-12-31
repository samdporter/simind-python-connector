"""SIMIND as a projector of SIRF images, with its output put on the data scale."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from simind_python_connector.normalisation import scale_to_reference
from simind_python_connector.utils import get_array


#: STIR's SPECTUB mirrors x relative to the attenuation image (UCL/STIR#452).
#: tests/recon/test_spectub_sentinel.py fails if upstream changes this.
SPECTUB_MIRRORS_X = True


def spectub_attenuation_array(mu_zyx: Any) -> Any:
    """Return a (z, y, x) mu array in the frame SPECTUB expects.

    STIR's SPECTUB matrix mirrors x relative to the attenuation image
    (UCL/STIR#452), so the array is flipped along x (the last axis) while
    ``SPECTUB_MIRRORS_X`` is true. The flip returns a contiguous copy; the
    input is never modified. Once upstream is fixed the array is returned
    unchanged.
    """
    if not SPECTUB_MIRRORS_X:
        return mu_zyx
    return np.ascontiguousarray(np.asarray(mu_zyx)[..., ::-1])


class SimindProjector:
    """Simulate an image with SIMIND in a fixed template geometry.

    SIMIND's output does not follow the magnitude of the image, because the
    source maximum voxel is always scaled to the effective budget
    (``MAX_SOURCE x quantization_scale``) of photon histories, not the whole
    map to ``MAX_SOURCE``. Every call is therefore put on the data scale in one
    of two ways:

    - normalise(outputs, image) returns a factor applied to every output
      (A2 route 2, e.g. reference_normaliser);
    - activity_mbq(image) returns the total activity, which SIMIND is given
      through Index 25 (A2 route 1); no factor is applied.

    rotate_views is passed on to the adaptor's run().
    """

    def __init__(
        self,
        adaptor: Any,
        template: Any,
        mu_map: Any,
        *,
        normalise: Optional[Callable[[dict, Any], float]] = None,
        activity_mbq: Optional[Callable[[Any], float]] = None,
        time_per_projection_s: float = 1.0,
        mask: Any = None,
        seed: Optional[int] = None,
        before_run: Optional[Callable[[Any, int], None]] = None,
        rotate_views: bool = False,
    ) -> None:
        if (normalise is None) == (activity_mbq is None):
            raise ValueError(
                "Give exactly one of normalise (scale to a reference) or "
                "activity_mbq (known activity)"
            )
        self.adaptor = adaptor
        self.template = template
        self.mu_map = mu_map
        self.normalise = normalise
        self.activity_mbq = activity_mbq
        self.time_per_projection_s = time_per_projection_s
        self.mask = mask
        self.seed = seed
        self.before_run = before_run
        self.rotate_views = rotate_views
        self.last_scale: Optional[float] = None
        self.last_outputs: Optional[dict[str, Any]] = None
        self._calls = 0

    def project(self, image: Any) -> dict[str, Any]:
        x = image.maximum(0)
        if self.mask is not None:
            x = x * self.mask
        if self._calls == 0:
            self.adaptor.set_mu_map(self.mu_map)
            self.adaptor.set_template(self.template)
        self.adaptor.set_source(x)
        if self.seed is not None:
            # A new seed per call keeps the MC noise of successive updates
            # independent. rotate_views itself uses one seed per view.
            step = (
                int(self.adaptor.get_config().get_value(29)) if self.rotate_views else 1
            )
            self.adaptor.add_runtime_switch("RR", self.seed + self._calls * step)
        if self.activity_mbq is not None:
            self.adaptor.set_activity(self.activity_mbq(x), self.time_per_projection_s)
        if self.before_run is not None:
            self.before_run(self.adaptor, self._calls)
        options = {"rotate_views": True} if self.rotate_views else {}
        outputs = self.adaptor.run(**options)
        scale = 1.0 if self.normalise is None else float(self.normalise(outputs, x))
        self._calls += 1
        self.last_scale = scale
        self.last_outputs = {key: value * scale for key, value in outputs.items()}
        return self.last_outputs


def _as_array(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    try:
        return get_array(value)
    except AttributeError:
        return value


def reference_normaliser(
    fast_model: Any,
    component: str = "geom_coll_primary",
    method: str = "sum",
    mask: Any = None,
    **scale_kwargs: Any,
) -> Callable[[dict, Any], float]:
    """Return normalise(outputs, image) for SimindProjector (A2 route 2).

    It scales SIMIND's component to fast_model.direct(image), so fast_model
    must be the full-data linear model, without an additive term. mask and
    scale_kwargs are passed on to scale_to_reference.
    """

    def normalise(outputs: dict, image: Any) -> float:
        return scale_to_reference(
            outputs[component].as_array(),
            fast_model.direct(image).as_array(),
            method=method,
            mask=_as_array(mask),
            **scale_kwargs,
        )

    return normalise


def measured_normaliser(
    measured: Any,
    component: str = "all_interactions",
    method: str = "sum",
    mask: Any = None,
    **scale_kwargs: Any,
) -> Callable[[dict, Any], float]:
    """Return normalise(outputs, image) for SimindProjector (A2 route 2).

    This is Dewaraja et al. 2017's global scatter-scaling model: one factor
    b = sum(Y) / sum(Y_SIM) from the measured data Y, applied to every output
    of the run. It scales SIMIND's component to measured. SCATTWIN users pass
    component="tot_wN". mask and scale_kwargs are passed on to scale_to_reference.
    """

    def normalise(outputs: dict, image: Any) -> float:
        return scale_to_reference(
            outputs[component].as_array(),
            measured.as_array(),
            method=method,
            mask=_as_array(mask),
            **scale_kwargs,
        )

    return normalise


class SimindComponent:
    """One scaled SIMIND output as a callable model, e.g. for ResidualCorrection."""

    def __init__(self, projector: SimindProjector, component: str) -> None:
        self.projector = projector
        self.component = component

    def __call__(self, image: Any) -> Any:
        return self.projector.project(image)[self.component]

    @property
    def last_scale(self) -> Optional[float]:
        return self.projector.last_scale
