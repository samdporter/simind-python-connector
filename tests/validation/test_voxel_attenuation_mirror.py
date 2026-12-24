"""SIMIND v9 smoke check for relative voxel source/density centring."""

import os

import numpy as np
import pytest

from simind_python_connector import SimindPythonConnector, configs
from simind_python_connector.core.types import ScoringRoutine


pytestmark = [
    pytest.mark.validation,
    pytest.mark.requires_simind,
    pytest.mark.skipif(
        os.environ.get("SIMIND_VERSION", "8") != "9",
        reason="The voxel density centring correction is specific to v9",
    ),
]


def _mirrored_primary(tmp_path, mirrored, mode):
    size = 24
    name = "mirror" if mirrored else "original"
    connector = SimindPythonConnector(
        configs.get("Example.yaml"),
        tmp_path / name,
        name,
        simind_version=9,
        target_photons_per_projection=200000,
    )
    connector.get_config().set_flag(11, True)
    for index, value in ((29, 2), (53, 0), (28, 0.4), (76, size), (77, size)):
        connector.add_config_value(index, value)
    source = np.zeros((size,) * 3, np.float32)
    density = np.zeros_like(source)
    source[12, 10, 12] = 1
    density[:, 10:16, :] = 5.0
    if mirrored:
        source = source[:, ::-1, :].copy()
        density = density[:, ::-1, :].copy()
    connector.configure_voxel_phantom(
        source,
        density,
        4,
        scoring_routine=ScoringRoutine.PENETRATE,
        mu_map_type="density",
    )
    if mode in ("library", "config_library"):
        # Code maps use the same centring as SIMIND's library phantoms.
        directory = tmp_path / name
        codes = np.where(density > 0, 1, 0).astype(np.uint8)
        codes[source > 0] = 2
        (directory / "coded.dat").write_bytes(codes.tobytes())
        (directory / "coded.bin").write_bytes(codes.tobytes())
        (directory / "phantom.zub").write_text(
            "== V8.0 Code Section 1 test\n"
            "outside                    0     0   0\n"
            "slab                       1  5000   0.000001\n"
            "source                     2  5000   1\n"
        )
        if mode == "library":
            connector._phantom_mode = "library"
        config = connector.get_config()
        config.set_value(14, -5)
        config.set_value(15, -5)
        config.set_value(45, 1)
        config.set_data_file(5, "coded")
        config.set_data_file(6, "coded")
        connector.add_runtime_switch("FZ", "phantom")
        connector.add_runtime_switch("NN", 200000)
    if mode == "config_density":
        # A point source is analytic while the absorber is a GenMap.
        connector.get_config().set_value(15, 5)
        connector.get_config().set_value(26, 0.2)
    if mode in ("config_source", "config_source_no_px"):
        # A box attenuator is analytic while the source is a GenMap.
        config = connector.get_config()
        config.set_value(14, 2)
        for index in (5, 6, 7):
            config.set_value(index, 4.8)
        config.set_value(26, 500)
    if mode in (
        "config",
        "config_library",
        "config_density",
        "config_source",
        "config_source_no_px",
    ):
        # Reopen the same files as configuration-defined maps without calling
        # configure_voxel_phantom on the simulation connector.
        raw_connector = SimindPythonConnector(
            connector.get_config(), tmp_path / name, name, simind_version=9
        )
        raw_connector.runtime_switches = connector.runtime_switches
        if mode == "config_density":
            raw_connector.add_runtime_switch("NN", 1)
        elif mode != "config_library":
            raw_connector.add_runtime_switch("NN", connector._resolved_target_nn)
        if mode == "config_source_no_px":
            raw_connector.add_runtime_switch("PX", None)
        connector = raw_connector
    connector.set_energy_windows([126], [154], [0])
    for key, value in (("FI", "tc99m"), ("CC", "ma-lehr"), ("RR", 7)):
        connector.add_runtime_switch(key, value)
    return connector.run(timeout=180)["geom_coll_primary"].projection.sum(axis=(1, 2))


@pytest.mark.parametrize(
    "mode",
    [
        "voxel",
        "config",
        "library",
        "config_library",
        "config_density",
        "config_source",
        "config_source_no_px",
    ],
)
def test_v9_mirrored_absorber_transmission(tmp_path, mode):
    original = _mirrored_primary(tmp_path, False, mode)
    mirrored = _mirrored_primary(tmp_path, True, mode)
    # Reflection exchanges the two opposing views. The thick slab amplifies
    # source/density misalignment, and primary counts exclude scattered photons.
    assert original[1] / mirrored[0] == pytest.approx(1.0, abs=0.12)
    assert original[0] / mirrored[1] == pytest.approx(1.0, abs=0.12)
