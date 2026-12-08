"""Sentinel for the SPECTUB x-mirror workaround (UCL/STIR#452).

STIR's SPECTUB matrix mirrors x relative to the attenuation image, so this
repository passes attenuation arrays through ``spectub_attenuation_array``,
which flips them along x while ``SPECTUB_MIRRORS_X`` is true. Other tests use
x-symmetric mu maps and cannot tell if upstream fixes the mirroring, so the
workaround would then silently become a bug.

This test uses an asymmetric mu: a sphere centred on an off-axis point source.
When the matrix mirrors x, the helper puts the sphere on the source and the
counts drop (about exp(-0.5 /cm * 2.21 cm) = 0.33). Flipping the helper's
output again puts the sphere on the far side (about 0.92). The same comparison
holds with the workaround disabled on a backend that does not mirror x.
Counts are relative to the no-attenuation case, so the test needs no SIMIND
run or calibration.

The STIR variant runs SPECTUB directly; the SIRF variant runs the same matrix
through SIRF's wrapper. If either fails, check whether UCL/STIR#452 was fixed
in that backend and rerun both variants before changing the shared flag.
"""

import numpy as np
import pytest

from simind_python_connector.builders import (
    STIRSPECTAcquisitionDataBuilder,
    STIRSPECTImageDataBuilder,
)
from simind_python_connector.recon import projector, spectub_attenuation_array
from simind_python_connector.utils import get_array


N = 32
VOXEL_MM = "4.42"
VIEWS = 32
RADIUS_MM = "200"
OFFSET = 8  # source offset from the grid centre along x, in voxels
SPHERE_RADIUS = 5  # voxels; centred on the source
MU_PER_CM = 0.5


def _phantom():
    c = N // 2
    sx = c + OFFSET
    source = np.zeros((N, N, N), dtype=np.float32)
    source[c, c, sx] = 1.0  # (z, y, x)
    z, y, x = np.indices((N, N, N))
    sphere = (x - sx) ** 2 + (y - c) ** 2 + (z - c) ** 2 <= SPHERE_RADIUS**2
    mu = np.where(sphere, MU_PER_CM, 0.0).astype(np.float32)  # 1/cm
    return source, mu


def _template(path, backend):
    return STIRSPECTAcquisitionDataBuilder(
        header_overrides={
            "!matrix size [1]": str(N),
            "!matrix size [2]": str(N),
            "!number of projections": str(VIEWS),
            "scaling factor (mm/pixel) [1]": VOXEL_MM,
            "scaling factor (mm/pixel) [2]": VOXEL_MM,
            "!direction of rotation": "CW",
            "start angle": "180",
            "Radius": RADIUS_MM,
        },
        backend=backend,
    ).build(output_path=path / "template")


def _image(array, backend, path=None):
    builder = STIRSPECTImageDataBuilder(
        {f"!matrix size [{i}]": str(N) for i in (1, 2, 3)}
        | {f"scaling factor (mm/pixel) [{i}]": VOXEL_MM for i in (1, 2, 3)},
        backend=backend,
    )
    builder.set_pixel_array(np.asarray(array, dtype=np.float32))
    return builder.build() if path is None else builder.build(output_path=path)


def _check(counts, mu):
    reference = counts(np.zeros_like(mu), "none")
    prepared = spectub_attenuation_array(mu)
    opposite = np.ascontiguousarray(prepared[..., ::-1])
    ratio_helper = counts(prepared, "helper") / reference
    ratio_opposite = counts(opposite, "opposite") / reference

    assert ratio_opposite > 0.5 and ratio_helper < 0.5 * ratio_opposite, (
        "The SPECTUB attenuation helper did not put the sphere on the source. "
        "Check whether the backend changed its x-axis convention (UCL/STIR#452) "
        "and verify both STIR and SIRF before changing SPECTUB_MIRRORS_X. "
        f"(helper={ratio_helper:.3f}, opposite={ratio_opposite:.3f})"
    )


@pytest.mark.unit
@pytest.mark.parametrize("backend_mirrors_x", [True, False])
def test_spectub_sentinel_accepts_the_matching_workaround(
    monkeypatch, backend_mirrors_x
):
    monkeypatch.setattr(projector, "SPECTUB_MIRRORS_X", backend_mirrors_x)
    _, mu = _phantom()

    def counts(mu_array, _name):
        if backend_mirrors_x:
            mu_array = mu_array[..., ::-1]
        if not mu_array.any():
            return 1.0
        return 0.33 if np.array_equal(mu_array, mu) else 0.92

    _check(counts, mu)


@pytest.mark.unit
@pytest.mark.requires_stir
def test_stir_spectub_attenuation_aligns_with_source(tmp_path):
    import stir

    template = _template(tmp_path, "stir")
    source, mu = _phantom()
    source_image = _image(source, "stir", tmp_path / "source")

    def counts(mu_array, name):
        matrix = stir.ProjMatrixByBinSPECTUB()
        matrix.set_keep_all_views_in_cache(False)
        matrix.set_resolution_model(0.0, 0.0, False)
        matrix.set_attenuation_image_sptr(
            _image(mu_array, "stir", tmp_path / f"mu_{name}")
        )
        projector = stir.ForwardProjectorByBinUsingProjMatrixByBin(matrix)
        projector.set_up(template.get_proj_data_info(), source_image)
        out = stir.ProjDataInMemory(
            template.get_exam_info(), template.get_proj_data_info()
        )
        projector.forward_project(out, source_image)
        return float(get_array(out).sum())

    _check(counts, mu)


@pytest.mark.unit
@pytest.mark.requires_sirf
def test_sirf_spectub_attenuation_aligns_with_source(tmp_path):
    import sirf.STIR as sirf

    sirf.AcquisitionData.set_storage_scheme("memory")
    template = _template(tmp_path, "sirf")
    source, mu = _phantom()
    source_image = _image(source, "sirf")

    def counts(mu_array, name):
        matrix = sirf.SPECTUBMatrix()
        matrix.set_attenuation_image(_image(mu_array, "sirf"))
        matrix.set_keep_all_views_in_cache(False)
        matrix.set_resolution_model(0.0, 0.0, False)
        model = sirf.AcquisitionModelUsingMatrix(matrix)
        model.set_up(template, source_image)
        return float(model.forward(source_image).as_array().sum())

    _check(counts, mu)


# STIR's SPECT view conventions that the SIMIND -> STIR conversion relies on
# (start angle + 180 deg in converters/simind_to_stir.py, Index 30 sign in
# SimindPythonConnector). Measured with STIR 6.3 (conda-forge): a point source
# at the centre, an attenuating slab on the low-row (y) or low-column (x) side,
# 8 views; the value is the centre of the arc of attenuated views, i.e. the
# view whose detector faces the slab. If this fails, STIR changed its
# start-angle / rotation-direction / axis convention: revisit both workarounds.
@pytest.mark.unit
@pytest.mark.requires_stir
@pytest.mark.parametrize(
    ("start_angle", "direction", "y_slab_view", "x_slab_view"),
    [("180", "CW", 0, 6), ("0", "CW", 4, 2), ("180", "CCW", 0, 2)],
)
def test_stir_spect_view_conventions(
    tmp_path, start_angle, direction, y_slab_view, x_slab_view
):
    import stir

    views = 8
    template = STIRSPECTAcquisitionDataBuilder(
        header_overrides={
            "!matrix size [1]": str(N),
            "!matrix size [2]": str(N),
            "!number of projections": str(views),
            "scaling factor (mm/pixel) [1]": VOXEL_MM,
            "scaling factor (mm/pixel) [2]": VOXEL_MM,
            "!direction of rotation": direction,
            "start angle": start_angle,
            "Radius": RADIUS_MM,
        },
        backend="stir",
    ).build(output_path=tmp_path / "template")
    c = N // 2
    source = np.zeros((N, N, N), dtype=np.float32)
    source[c, c, c] = 1.0
    source_image = _image(source, "stir", tmp_path / "source")

    def least_counts_view(mu, name):
        matrix = stir.ProjMatrixByBinSPECTUB()
        matrix.set_keep_all_views_in_cache(False)
        matrix.set_resolution_model(0.0, 0.0, False)
        matrix.set_attenuation_image_sptr(
            _image(spectub_attenuation_array(mu), "stir", tmp_path / name)
        )
        projector = stir.ForwardProjectorByBinUsingProjMatrixByBin(matrix)
        projector.set_up(template.get_proj_data_info(), source_image)
        out = stir.ProjDataInMemory(
            template.get_exam_info(), template.get_proj_data_info()
        )
        projector.forward_project(out, source_image)
        per_view = np.squeeze(get_array(out)).sum(axis=(0, 2))  # (axial, view, bin)
        assert per_view.shape == (views,)
        # Oblique views cross more slab than the facing view, so use the
        # circular centre of the attenuated arc rather than the darkest view.
        weight = per_view.max() - per_view
        angle = 2 * np.pi * np.arange(views) / views
        centre = np.angle(np.sum(weight * np.exp(1j * angle)))
        return int(round(centre / (2 * np.pi) * views)) % views

    y_slab = np.zeros((N, N, N), dtype=np.float32)
    y_slab[:, : c - 3, :] = MU_PER_CM
    x_slab = np.zeros((N, N, N), dtype=np.float32)
    x_slab[:, :, : c - 3] = MU_PER_CM

    assert least_counts_view(y_slab, "mu_y") == y_slab_view
    assert least_counts_view(x_slab, "mu_x") == x_slab_view
