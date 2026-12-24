"""Simulate Y-90 bremsstrahlung from a synthetic liver after radioembolisation."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simind_python_connector import SimindPythonConnector, configs, y90
from simind_python_connector.utils.interfile import ProjectionGeometry


output_dir = Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output"))
output_dir = output_dir / "y90_post_radioembolization"
VOXEL_MM = 4.0
GRID = 64

z, y, x = (np.indices((GRID,) * 3) - 31.5) * VOXEL_MM


def ellipsoid(centre, radii):
    return sum(((p - c) / r) ** 2 for p, c, r in zip((x, y, z), centre, radii)) <= 1


liver = ellipsoid((-28, 0, 0), (78, 62, 70)) | ellipsoid((34, 0, 0), (40, 36, 44))
hot = ellipsoid((-42, -8, 2), (16, 16, 16))
cold = ellipsoid((-4, 18, -22), (12, 12, 12))
activity = np.select([hot, cold, liver], [2.5, 0.35, 1.0], 0.0)
density = np.where(liver, 1.05, 0.0)

connector = SimindPythonConnector(
    configs.get("AnyScan.yaml"),
    output_dir,
    "y90_liver",
    target_photons_per_projection=10_000_000,
)
connector.configure_acquisition(
    ProjectionGeometry(
        num_projections=1,
        extent_deg=360.0,
        direction="CCW",
        start_angle_deg=180.0,
        radius_mm=300.0,
        radii_mm=None,
        num_bins=GRID,
        num_axial=GRID,
        bin_size_mm=VOXEL_MM,
        axial_size_mm=VOXEL_MM,
        image_duration_s=20.0,
    )
)
y90.configure_y90_simind(
    connector,
    source=activity,
    density=density,
    voxel_size_mm=VOXEL_MM,
    activity_mbq=100.0,
    time_per_projection_s=20.0,
)
connector.add_runtime_switch("RR", 1)
projection = connector.run()["tot_w1"].projection[0]
print(f"Counts, 75-225 keV: {projection.sum():.0f}")

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), constrained_layout=True)
for ax, view, title in (
    (axes[0], activity.sum(axis=1), "Activity"),
    (axes[1], projection, "Projection, 75–225 keV"),
):
    ax.imshow(view, cmap="magma", vmax=np.percentile(view, 99.8))
    ax.set_title(title)
    ax.set_axis_off()
fig.savefig(output_dir / "y90_post_radioembolization.png", dpi=110)
