import os
from typing import NamedTuple

import numpy as np
import pytest

from simind_python_connector.builders import (
    STIRSPECTAcquisitionDataBuilder,
    STIRSPECTImageDataBuilder,
)
from simind_python_connector.configs import get
from simind_python_connector.core.types import (
    DEFAULT_QUANTIZATION_SCALE,
    ScoringRoutine,
)
from simind_python_connector.normalisation import scale_to_reference
from simind_python_connector.recon import spectub_attenuation_array
from simind_python_connector.utils.interfile import (
    check_geometry_match,
    read_header,
    read_projection_geometry,
)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.ci_skip,
    pytest.mark.requires_sirf,
    pytest.mark.requires_simind,
]


class _Profile(NamedTuple):
    """Compute budget and acceptance thresholds for the A3 geometry checks."""

    name: str
    grid: int
    views: int
    quantization_scale: float
    min_correlation: float
    max_centre_gap: float


# Smoke runs cheaply (16^3 voxels, 8 views, 10 photon histories per voxel) and
# is the default. The full profile is the standing A3 release gate: 64^3
# voxels, 60 views, 500 photon histories per voxel.
_SMOKE_PROFILE = _Profile(
    name="smoke",
    grid=16,
    views=8,
    quantization_scale=0.02 * DEFAULT_QUANTIZATION_SCALE,
    min_correlation=0.5,
    max_centre_gap=1.0,
)
_FULL_PROFILE = _Profile(
    name="full",
    grid=64,
    views=60,
    quantization_scale=1.0 * DEFAULT_QUANTIZATION_SCALE,
    min_correlation=0.9,
    max_centre_gap=1.0,
)
_PROFILE_ENV = "SIMIND_A3_FULL_VALIDATION"


def _select_profile() -> _Profile:
    return _FULL_PROFILE if os.getenv(_PROFILE_ENV) == "1" else _SMOKE_PROFILE


PROFILE = _select_profile()
_N = PROFILE.grid
_VIEWS = PROFILE.views
_VOXEL = 4.42
_SPHERE_RADIUS_SQ = max(1, (_N // 10) ** 2)
_ISOTROPIC = (_VOXEL, _VOXEL, _VOXEL)
# Offsets in voxels, scaled from the 64^3 full profile (dx=7, dy=5, dz=3) and
# kept at least 1 so all three axes are exercised. A source at (dx, dy) projects
# to dx*cos(theta) + dy*sin(theta), which is unchanged by theta -> -theta only
# when dy = 0, so a wrong rotation sign is visible only through dy. dz checks
# the axial placement and the rod checks that mu is not x-symmetric.
_SPHERE_DX = max(3, round(7 * _N / 64))
_SPHERE_DY = max(2, round(5 * _N / 64))
_SPHERE_DZ = max(1, round(3 * _N / 64))
_ROD_OFFSET = (0.15 * _N, -0.15 * _N)  # (x, y) voxels from the axis
_ROD_RADIUS_SQ = max(1, _N // 16) ** 2


def _image(array, voxel):
    dims = array.shape
    builder = STIRSPECTImageDataBuilder(
        {
            "!matrix size [1]": str(dims[2]),
            "!matrix size [2]": str(dims[1]),
            "!matrix size [3]": str(dims[0]),
            "scaling factor (mm/pixel) [1]": str(voxel[2]),
            "scaling factor (mm/pixel) [2]": str(voxel[1]),
            "scaling factor (mm/pixel) [3]": str(voxel[0]),
        },
        backend="sirf",
    )
    builder.set_pixel_array(array.astype(np.float32))
    return builder.build()


def _phantom(dims=(_N, _N, _N)):
    """Water cylinder with a hot sphere and a dense rod off the axis, in voxels."""
    z, y, x = np.indices(dims)
    cz, cy, cx = (d / 2 for d in dims)
    body = ((x - cx) ** 2 + (y - cy) ** 2 <= (0.35 * dims[2]) ** 2) & (
        np.abs(z - cz) <= 0.3 * dims[0]
    )
    hot = (
        (x - cx - _SPHERE_DX) ** 2
        + (y - cy - _SPHERE_DY) ** 2
        + (z - cz - _SPHERE_DZ) ** 2
    ) <= _SPHERE_RADIUS_SQ
    rod = (
        (x - cx - _ROD_OFFSET[0]) ** 2 + (y - cy - _ROD_OFFSET[1]) ** 2
    ) <= _ROD_RADIUS_SQ
    activity = np.where(body, 1.0, 0.0) + np.where(hot, 4.0, 0.0)
    mu = np.where(body, 0.15, 0.0)
    mu = np.where(body & rod, 0.30, mu)  # dense rod, off-centre and asymmetric
    return activity.astype(np.float32), mu.astype(np.float32)


def _template(tmp_path, direction="CW", radii=None):
    overrides = {
        "!matrix size [1]": str(_N),
        "!matrix size [2]": str(_N),
        "!number of projections": str(_VIEWS),
        "scaling factor (mm/pixel) [1]": str(_VOXEL),
        "scaling factor (mm/pixel) [2]": str(_VOXEL),
        "!direction of rotation": direction,
        "start angle": "180",
        "Radius": "250",
    }
    builder = STIRSPECTAcquisitionDataBuilder(
        header_overrides=overrides, backend="sirf"
    )
    if radii is not None:
        builder.header.pop("Radius")
        builder.header["orbit"] = "non-circular"
        builder.header["Radii"] = "{" + ", ".join(f"{r:.1f}" for r in radii) + "}"
    return builder.build(output_path=tmp_path / "template")


def _per_view_centres(data):
    """Centre of mass (axial, bin) of each view of an (axial, view, bin) array."""
    axial_idx = np.arange(data.shape[0])[:, None]
    bin_idx = np.arange(data.shape[2])[None, :]
    centres = []
    for view in range(data.shape[1]):
        plane = data[:, view, :]
        total = plane.sum()
        centres.append(
            ((plane * axial_idx).sum() / total, (plane * bin_idx).sum() / total)
        )
    return np.array(centres)


def _simulate_and_compare(label, tmp_path, template, simind_inputs, reference_inputs):
    """simind_inputs and reference_inputs are (activity, mu, voxel sizes in mm).

    They describe the same object; SPECTUB gets the reference version.
    """
    import sirf.STIR as sirf

    from simind_python_connector import SirfSimindAdaptor

    activity, mu, voxel = simind_inputs
    adaptor = SirfSimindAdaptor(
        get("Example.yaml"),
        str(tmp_path / "sim"),
        "case01",
        quantization_scale=PROFILE.quantization_scale,
        scoring_routine=ScoringRoutine.PENETRATE,
    )
    adaptor.set_template(template)
    adaptor.set_source(_image(activity, voxel))
    adaptor.set_mu_map(_image(mu, voxel))
    adaptor.add_runtime_switch("CC", "ma-lehr")
    adaptor.add_runtime_switch("RR", 12345)
    adaptor.add_config_value(53, 0)  # analytical collimator, no penetration
    adaptor.add_config_value(19, 2)  # emit within the collimator acceptance angle
    outputs = adaptor.run()

    primary = outputs["geom_coll_primary"]
    _ = primary - template  # same geometry as the template
    for key, output in outputs.items():
        assert (
            check_geometry_match(
                read_projection_geometry(read_header(output)),
                read_projection_geometry(read_header(template)),
            )
            == []
        ), key

    ref_activity, ref_mu, ref_voxel = reference_inputs
    ref_source = _image(ref_activity, ref_voxel)
    matrix = sirf.SPECTUBMatrix()
    matrix.set_attenuation_image(_image(spectub_attenuation_array(ref_mu), ref_voxel))
    matrix.set_keep_all_views_in_cache(True)
    matrix.set_resolution_model(0.0, 0.0, False)  # no PSF
    model = sirf.AcquisitionModelUsingMatrix(matrix)
    model.set_up(template, ref_source)
    reference = model.forward(ref_source)

    sim = np.squeeze(primary.as_array())  # (axial, view, bin)
    ref = np.squeeze(reference.as_array())
    # A2's check 3 is "by construction", so pin the default sum-of-counts ratio;
    # the trimmed recipe in docs/normalisation.rst is for measured references.
    scale = scale_to_reference(sim, ref, method="sum")
    scaled_sim = scale * sim
    assert scaled_sim.sum() == pytest.approx(ref.sum(), rel=1e-6)
    per_view = ref.sum(axis=(0, 2)) / sim.sum(axis=(0, 2))
    spread = per_view.std() / per_view.mean()
    correlation = np.corrcoef(sim.ravel(), ref.ravel())[0, 1]
    centre_gap = np.abs(_per_view_centres(sim) - _per_view_centres(ref)).max()
    print(
        f"[{PROFILE.name}] {label}: grid={_N}^3 views={_VIEWS} "
        f"quantization_scale={PROFILE.quantization_scale} "
        f"scale={scale:.4g} sim sum={sim.sum():.6g} "
        f"scaled sum={scaled_sim.sum():.6g} reference sum={ref.sum():.6g} "
        f"per-view ratio spread={spread:.3f} correlation={correlation:.3f} "
        f"max centre gap={centre_gap:.2f} bins"
    )
    return correlation, centre_gap


@pytest.mark.parametrize("direction", ["CW", "CCW"])
def test_simind_in_template_geometry_matches_spectub(tmp_path, direction):
    activity, mu = _phantom()
    inputs = (activity, mu, _ISOTROPIC)
    correlation, centre_gap = _simulate_and_compare(
        direction, tmp_path, _template(tmp_path, direction), inputs, inputs
    )
    assert correlation > PROFILE.min_correlation
    assert centre_gap <= PROFILE.max_centre_gap


def test_simind_non_circular_orbit_matches_spectub(tmp_path):
    angles = np.linspace(0, 2 * np.pi, _VIEWS, endpoint=False)
    # Period 360 degrees with no symmetry about 0 or 180 degrees, so a reversed
    # or offset .cor order changes the radii. The 220 mm minimum is far outside
    # the body (at most 0.35 * _N * _VOXEL mm from the axis).
    radii = 250 + 30 * np.cos(angles - 0.7)  # 220-280 mm
    activity, mu = _phantom()
    inputs = (activity, mu, _ISOTROPIC)
    correlation, centre_gap = _simulate_and_compare(
        "non-circular", tmp_path, _template(tmp_path, radii=radii), inputs, inputs
    )
    assert correlation > PROFILE.min_correlation
    assert centre_gap <= PROFILE.max_centre_gap


def test_simind_anisotropic_voxels_match_spectub(tmp_path):
    # SIMIND gets 8.84 mm slices. SPECTUB gets the same object with every
    # slice repeated, i.e. 4.42 mm slices that match the projection rows.
    activity, mu = _phantom(dims=(_N // 2, _N, _N))
    simind_inputs = (activity, mu, (2 * _VOXEL, _VOXEL, _VOXEL))
    reference_inputs = (
        np.repeat(activity, 2, axis=0),
        np.repeat(mu, 2, axis=0),
        _ISOTROPIC,
    )
    correlation, centre_gap = _simulate_and_compare(
        "anisotropic", tmp_path, _template(tmp_path), simind_inputs, reference_inputs
    )
    assert correlation > PROFILE.min_correlation
    assert centre_gap <= PROFILE.max_centre_gap
