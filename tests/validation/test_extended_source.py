"""Spatial smoke check for completed runs with an incorrect source distribution.

Set SIMIND_VERSION to the installed major version. Set SIMIND_MPI_BIN to a
matching MPI executable to include the optional split-projection comparison.
"""

import os

import numpy as np
import pytest

from simind_python_connector import SimindPythonConnector
from simind_python_connector.configs import get
from simind_python_connector.core.types import (
    DEFAULT_QUANTIZATION_SCALE,
    ScoringRoutine,
)


pytestmark = [pytest.mark.validation, pytest.mark.requires_simind]

SIZE = 48
VIEWS = 8


def _run_extended(directory, prefix, version, seed, processes=None):
    z, y, x = np.indices((SIZE,) * 3)
    body = ((x - 23.5) ** 2 + (y - 23.5) ** 2 < 17**2) & (z >= 4) & (z < 44)
    source = np.zeros((SIZE,) * 3, np.float32)
    # Three separated axial bands, with different transverse positions and weights.
    for low, cx, cy, weight in ((7, 18, 22, 1.0), (21, 26, 20, 0.7), (35, 24, 29, 1.2)):
        region = (z >= low) & (z < low + 6) & ((x - cx) ** 2 + (y - cy) ** 2 < 6**2)
        source[region] = weight
    connector = SimindPythonConnector(
        get("Example.yaml"),
        directory,
        prefix,
        simind_version=version,
        quantization_scale=0.065 * DEFAULT_QUANTIZATION_SCALE,
    )
    for index, value in ((29, VIEWS), (76, SIZE), (77, SIZE)):
        connector.add_config_value(index, value)
    connector.configure_voxel_phantom(
        source,
        np.where(body, 0.15, 0).astype(np.float32),
        4.0,
        scoring_routine=ScoringRoutine.SCATTWIN,
    )
    connector.set_energy_windows([126], [154], [0])
    for key, value in (
        ("FI", "tc99m"),
        ("CC", "ma-lehr"),
        ("CA", 0),
        ("NN", 1),
        ("RR", seed),
    ):
        connector.add_runtime_switch(key, value)
    if processes:
        connector.set_mpi(processes, split_projections=True)
    image = connector.run(timeout=300)["tot_w1"].projection
    assert image.shape == (VIEWS, SIZE, SIZE)
    assert np.isfinite(image).all() and (image >= 0).all() and image.sum() > 0
    assert (image.sum(axis=(1, 2)) > 0).all(), "every view must contain counts"
    return image


def _band_fractions(image):
    totals = image.sum(axis=(1, 2))
    return np.array(
        [part.sum(axis=(1, 2)) / totals for part in np.split(image, 3, axis=1)]
    )


def _spatial_distance(reference, candidate):
    # Pool 8x8 pixels to reduce Monte Carlo noise, preserving view and position.
    def pooled(image):
        block = image.reshape(VIEWS, SIZE // 8, 8, SIZE // 8, 8).sum(axis=(2, 4))
        return block / block.sum(axis=(1, 2), keepdims=True)

    return float(np.max(np.abs(pooled(reference) - pooled(candidate)).sum(axis=(1, 2))))


@pytest.fixture(scope="module")
def serial_images(tmp_path_factory, engine):
    directory = tmp_path_factory.mktemp("extended")
    return tuple(
        _run_extended(directory, f"ext{seed}", engine.version, seed)
        for seed in (17, 29)
    )


def test_extended_serial_spatial_distribution(validate, serial_images):
    """All three source bands must be visible in each independent serial run."""
    for i, image in enumerate(serial_images):
        validate(
            f"serial{i}_minimum_axial_band_fraction",
            float(_band_fractions(image).min()),
            lower=0.12,
            smoke=True,
        )
    validate(
        "serial_spatial_distance",
        _spatial_distance(*serial_images),
        upper=0.45,
        smoke=True,
    )


@pytest.mark.skipif(
    not os.environ.get("SIMIND_MPI_BIN"), reason="matching SIMIND_MPI_BIN not selected"
)
def test_extended_mpi_spatial_distribution(validate, serial_images, tmp_path, engine):
    """Check every split view against serial, including source-band coverage."""
    reference = serial_images[0]
    candidate = _run_extended(tmp_path, "extmpi", engine.version, 43, processes=2)
    validate(
        "mpi_minimum_axial_band_fraction",
        float(_band_fractions(candidate).min()),
        lower=0.12,
        smoke=True,
    )
    validate(
        "mpi_spatial_distance",
        _spatial_distance(reference, candidate),
        upper=0.45,
        smoke=True,
    )
    validate(
        "mpi_total_ratio",
        float(candidate.sum() / reference.sum()),
        lower=0.85,
        upper=1.15,
        smoke=True,
    )
