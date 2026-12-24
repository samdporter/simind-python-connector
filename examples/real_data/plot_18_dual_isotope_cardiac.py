"""Simulate dual-isotope cardiac SPECT window cross-talk."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simind_python_connector import configs
from simind_python_connector.connectors import SimindPythonConnector
from simind_python_connector.core.types import ScoringRoutine
from simind_python_connector.physics import (
    EmissionComponent,
    EmissionSpectrum,
    configure_simind_spectrum,
    run_multi_component,
)
from simind_python_connector.utils.interfile import ProjectionGeometry
from simind_python_connector.utils.projection_metrics import projection_view0


VOXEL_MM = 4.0
GRID = 32
WINDOWS = ((126.0, 154.0), (154.0, 184.0))


def cardiac_maps() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return myocardium, relative MIBI perfusion, and relative BMIPP maps."""
    z, y, x = np.indices((GRID, GRID, GRID), dtype=np.float32)
    center = (GRID - 1) / 2
    # Elliptical short-axis myocardial ring centred in a shared torso phantom.
    r = np.sqrt(((x - center) / 7.0) ** 2 + ((y - center) / 5.5) ** 2)
    myocardium = (r >= 0.68) & (r <= 1.0) & (np.abs(z - center) <= 5)
    perfusion = myocardium.astype(np.float32)
    metabolism = myocardium.astype(np.float32)
    # A matched inferior defect in both tracers, with milder BMIPP reduction.
    inferior = myocardium & (y > center) & (x > center - 4) & (x < center + 4)
    perfusion[inferior] = 0.30
    metabolism[inferior] = 0.55
    # Small anterior mismatch region illustrates metabolism/perfusion difference.
    anterior = myocardium & (y < center - 3) & (x > center - 1) & (x < center + 4)
    metabolism[anterior] = 0.72
    torso = ((x - center) / 14) ** 2 + ((y - center) / 12) ** 2 <= 1
    density = np.full((GRID, GRID, GRID), 0.001, dtype=np.float32)
    density[torso] = 1.0
    return perfusion, metabolism, density


def run(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    perfusion, metabolism, density = cardiac_maps()
    geometry = ProjectionGeometry(
        num_projections=6,
        extent_deg=360.0,
        direction="CCW",
        start_angle_deg=360.0,
        radius_mm=250.0,
        radii_mm=None,
        num_bins=GRID,
        num_axial=GRID,
        bin_size_mm=VOXEL_MM,
        axial_size_mm=VOXEL_MM,
        image_duration_s=20.0,
    )
    spectra = {
        "mibi": EmissionSpectrum(
            "tc99m_mibi", np.array([140.5]), np.array([0.89]), "discrete", None
        ),
        "bmipp": EmissionSpectrum(
            "i123_bmipp", np.array([159.0]), np.array([0.83]), "discrete", None
        ),
    }
    activity = perfusion + metabolism
    components = (
        EmissionComponent("mibi", spectra["mibi"], activity_zyx=perfusion),
        EmissionComponent("bmipp", spectra["bmipp"], activity_zyx=metabolism),
    )

    def simulate(
        name: str,
        source: np.ndarray,
        spectrum: EmissionSpectrum,
        act_mbq: float,
    ):
        connector = SimindPythonConnector(
            configs.get("AnyScan.yaml"),
            output_dir=output / name,
            output_prefix=f"cardiac_{name}",
            quantization_scale=0.01,
        )
        connector.configure_acquisition(geometry)
        connector.configure_voxel_phantom(
            source=source,
            mu_map=density,
            voxel_size_mm=VOXEL_MM,
            scoring_routine=ScoringRoutine.SCATTWIN,
            mu_map_type="density",
        )
        configure_simind_spectrum(
            connector,
            spectrum,
            window_low_kev=[w[0] for w in WINDOWS],
            window_high_kev=[w[1] for w in WINDOWS],
            collimator="ma-megp",
        )
        connector.add_config_value(25, act_mbq * geometry.image_duration_s)
        connector.add_runtime_switch("NN", 1)
        # CA=0 returns total SCATTWIN counts for each energy window.
        connector.add_runtime_switch("CA", 0)
        connector.add_runtime_switch("RR", 8127 if name == "mibi" else 8128)
        return connector.run()

    result = run_multi_component(
        simulate,
        components,
        activity,
        density,
        (VOXEL_MM,) * 3,
        total_activity_mbq=10.0,
    )
    if not np.isclose(sum(result.component_scales.values()), 1.0):
        raise RuntimeError("Component activity scales must sum to one.")
    for name, scale in result.component_scales.items():
        print(f"{name}: effective activity={10.0 * scale:.2f} MBq")
    views = {}
    for isotope in ("mibi", "bmipp"):
        windows = result.component_outputs[isotope]
        views[isotope] = [
            projection_view0(windows[f"tot_w{i}"].projection) for i in (1, 2)
        ]

    vmax = max(float(view.max()) for pair in views.values() for view in pair)
    vmax = max(vmax, 1e-12)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    panels = [
        (perfusion[GRID // 2], "Tc-99m MIBI source", "viridis", None),
        (views["mibi"][0], "MIBI in 126–154 keV", "magma", vmax),
        (views["mibi"][1], "MIBI in 154–184 keV", "magma", vmax),
        (metabolism[GRID // 2], "I-123 BMIPP source", "viridis", None),
        (views["bmipp"][0], "BMIPP in 126–154 keV", "magma", vmax),
        (views["bmipp"][1], "BMIPP in 154–184 keV", "magma", vmax),
    ]
    for axis, (image, title, cmap, projection_vmax) in zip(axes.flat, panels):
        axis.imshow(image, cmap=cmap, vmin=0.0, vmax=projection_vmax)
        axis.set_title(title)
        axis.axis("off")
    fig.savefig(output / "dual_isotope_cardiac.png", dpi=150)
    plt.show()
    for index, window in enumerate(WINDOWS, start=1):
        by_isotope = {
            name: float(
                result.component_outputs[name][f"tot_w{index}"].projection.sum()
            )
            for name in ("mibi", "bmipp")
        }
        total = float(result.total_outputs[f"tot_w{index}"].projection.sum())
        print(
            f"{window[0]:.0f}-{window[1]:.0f} keV: total={total:.1f}, "
            f"MIBI={by_isotope['mibi']:.1f} "
            f"({by_isotope['mibi'] / max(total, 1e-12):.1%}), "
            f"BMIPP={by_isotope['bmipp']:.1f} "
            f"({by_isotope['bmipp'] / max(total, 1e-12):.1%})"
        )
    return output / "dual_isotope_cardiac.png"


if __name__ == "__main__":
    simind = os.environ.get("SIMIND_BIN", "simind")
    if not (Path(simind).is_file() or shutil.which(simind)):
        raise RuntimeError("Set SIMIND_BIN to a SIMIND executable.")
    out = (
        Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output"))
        / "dual_isotope_cardiac"
    )
    run(out)
