"""Model post-radioembolisation Y-90 bremsstrahlung in a synthetic liver.

The source combines density-aware isotropic beta transport for external
bremsstrahlung with a local internal-bremsstrahlung component, simulated
separately to show each one. ``y90.configure_y90_simind`` does both in one run
when only the total is needed. Run with
``SIMIND_BIN`` set to a SIMIND executable.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from simind_python_connector import configs, physics, y90
from simind_python_connector.connectors import SimindPythonConnector
from simind_python_connector.core.types import ScoringRoutine
from simind_python_connector.utils.interfile import ProjectionGeometry


VOXEL_MM = 4.0
GRID = 64
WINDOW_KEV = (75.0, 225.0)


def synthetic_liver() -> tuple[np.ndarray, np.ndarray]:
    """Return liver activity (relative) and tissue density on a 64³ grid."""
    z, yy, xx = np.indices((GRID, GRID, GRID), dtype=np.float32)
    x = (xx - 31.5) * VOXEL_MM
    y = (yy - 31.5) * VOXEL_MM
    z = (z - 31.5) * VOXEL_MM
    # Right-lobe-shaped ellipsoid, with a smaller medial extension.
    liver = ((x + 28) / 78) ** 2 + (y / 62) ** 2 + (z / 70) ** 2 <= 1
    liver |= ((x - 34) / 40) ** 2 + (y / 36) ** 2 + (z / 44) ** 2 <= 1
    density = np.full((GRID, GRID, GRID), 0.001, dtype=np.float32)
    density[liver] = 1.05
    activity = np.zeros_like(density)
    activity[liver] = 1.0
    # Lesion radii are 16 mm and 12 mm; deposition differs from background.
    lesion_a = ((x + 42) ** 2 + (y + 8) ** 2 + (z - 2) ** 2) <= 16**2
    lesion_b = ((x + 4) ** 2 + (y - 18) ** 2 + (z + 22) ** 2) <= 12**2
    activity[lesion_a & liver] = 2.5
    activity[lesion_b & liver] = 0.35
    return activity, density


def run(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    activity, density = synthetic_liver()
    geometry = ProjectionGeometry(
        num_projections=2,
        extent_deg=360.0,
        direction="CCW",
        start_angle_deg=360.0,
        radius_mm=300.0,
        radii_mm=None,
        num_bins=GRID,
        num_axial=GRID,
        bin_size_mm=VOXEL_MM,
        axial_size_mm=VOXEL_MM,
        image_duration_s=20.0,
    )

    def simulate(
        name: str, source: np.ndarray, spectrum: physics.EmissionSpectrum, act_mbq
    ):
        connector = SimindPythonConnector(
            configs.get("AnyScan.yaml"),
            output_dir=output / name,
            output_prefix=f"y90_liver_{name}",
            target_photons_per_projection=5_000_000,
        )
        connector.configure_acquisition(geometry)
        connector.configure_voxel_phantom(
            source, density, VOXEL_MM, ScoringRoutine.SCATTWIN, "density"
        )
        physics.configure_simind_spectrum(
            connector,
            spectrum,
            window_low_kev=[WINDOW_KEV[0]],
            window_high_kev=[WINDOW_KEV[1]],
            collimator="ma-mlegp",
        )
        connector.set_activity(act_mbq, 20.0)
        connector.add_runtime_switch("RR", 1 if name == "eb" else 2)
        return connector.run()

    result = physics.run_multi_component(
        simulate,
        y90.y90_components(),
        activity,
        density,
        (VOXEL_MM,) * 3,
        total_activity_mbq=100.0,
    )
    key = "tot_w1"
    eb = np.asarray(result.component_outputs["eb"][key].projection, dtype=float)[0]
    ib = np.asarray(result.component_outputs["ib"][key].projection, dtype=float)[0]
    total = np.asarray(result.total_outputs[key].projection, dtype=float)[0]
    if not np.allclose(total, eb + ib, rtol=1e-5, atol=1e-5):
        raise RuntimeError("combined projection does not equal EB + IB")
    displayed = tuple(gaussian_filter(image, sigma=0.6) for image in (eb, ib, total))
    vmax = float(
        np.percentile(np.concatenate([image.ravel() for image in displayed]), 99.5)
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), constrained_layout=True)
    for axis, image, title in zip(
        axes,
        displayed,
        ("External bremsstrahlung", "Internal bremsstrahlung", "Combined"),
    ):
        axis.imshow(image, cmap="magma", origin="lower", vmin=0, vmax=vmax)
        axis.set_title(title, fontsize=10)
        axis.set_axis_off()
    fig.savefig(output / "y90_post_radioembolization.png", dpi=160)
    plt.close(fig)
    print(f"IB detected-count share in view 1: {ib.sum() / total.sum():.4%}")
    print(
        f"View 1 sums EB/IB/combined: {eb.sum():.6g}, {ib.sum():.6g}, {total.sum():.6g}"
    )
    return output / "y90_post_radioembolization.png"


if __name__ == "__main__":
    destination = (
        Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output"))
        / "real_data"
        / "y90_post_radioembolization"
    )
    print(run(destination))
