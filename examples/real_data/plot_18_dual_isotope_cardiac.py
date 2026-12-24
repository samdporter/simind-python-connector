"""Simulate Tc-99m and I-123 in the heart, each in both energy windows."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simind_python_connector import SimindPythonConnector, configs, physics
from simind_python_connector.utils.interfile import ProjectionGeometry


output_dir = Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output"))
output_dir = output_dir / "dual_isotope_cardiac"
VOXEL_MM = 4.0
GRID = 32
WINDOWS = ((126, 154), (154, 184))

z, y, x = np.indices((GRID,) * 3) - 15.5
radius = np.hypot(x / 7, y / 5.5)
heart = (radius >= 0.68) & (radius <= 1) & (np.abs(z) <= 5)
inferior = heart & (y > 0) & (np.abs(x) < 4)
anterior = heart & (y < -3) & (x > -1) & (x < 4)
perfusion = np.select([inferior, heart], [0.3, 1.0], 0.0)
metabolism = np.select([inferior, anterior, heart], [0.55, 0.72, 1.0], 0.0)
density = (np.hypot(x / 14, y / 12) <= 1).astype(float)


def simulate(name, source, spectrum, activity_mbq):
    connector = SimindPythonConnector(
        configs.get("AnyScan.yaml"),
        output_dir,
        name,
        target_photons_per_projection=1_000_000,
    )
    connector.configure_acquisition(
        ProjectionGeometry(
            num_projections=1,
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
    )
    connector.configure_voxel_phantom(source, density, VOXEL_MM, mu_map_type="density")
    physics.configure_simind_spectrum(
        connector,
        spectrum,
        window_low_kev=[low for low, _ in WINDOWS],
        window_high_kev=[high for _, high in WINDOWS],
        collimator="ma-megp",
    )
    connector.set_activity(activity_mbq, 20.0)
    connector.add_runtime_switch("RR", 1 if name == "mibi" else 2)
    return connector.run()


result = physics.run_multi_component(
    simulate,
    [
        physics.EmissionComponent("mibi", "tc99m", perfusion),
        physics.EmissionComponent("bmipp", "i123", metabolism),
    ],
    perfusion + metabolism,
    density,
    (VOXEL_MM,) * 3,
    total_activity_mbq=10.0,
)
views = {
    name: [outputs[f"tot_w{i}"].projection[0] for i in (1, 2)]
    for name, outputs in result.component_outputs.items()
}
for i, (low, high) in enumerate(WINDOWS):
    share = views["bmipp"][i].sum() / (views["mibi"][i] + views["bmipp"][i]).sum()
    print(f"I-123 counts at {low}-{high} keV: {share:.1%}")

fig, axes = plt.subplots(2, 3, figsize=(9, 6), constrained_layout=True)
brightest = max(view.max() for pair in views.values() for view in pair)
for row, name, label, source in (
    (axes[0], "mibi", "Tc-99m MIBI", perfusion),
    (axes[1], "bmipp", "I-123 BMIPP", metabolism),
):
    row[0].imshow(source[GRID // 2], vmin=0)
    row[0].set_title(f"{label} source")
    for ax, view, (low, high) in zip(row[1:], views[name], WINDOWS):
        ax.imshow(view, cmap="magma", vmin=0, vmax=brightest)
        ax.set_title(f"{label}, {low}–{high} keV")
for ax in axes.flat:
    ax.set_axis_off()
fig.savefig(output_dir / "dual_isotope_cardiac.png", dpi=110)
