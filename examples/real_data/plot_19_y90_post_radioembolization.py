"""Model post-radioembolisation Y-90 bremsstrahlung in a synthetic liver.

The source combines density-aware isotropic beta transport for external
bremsstrahlung with a local internal-bremsstrahlung component. Run with
``SIMIND_BIN`` set to a SIMIND executable.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from simind_python_connector import configs, y90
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
        component: str, source: np.ndarray, spectrum: y90.Y90Spectrum, act_mbq: float
    ):
        component_dir = output / component
        connector = SimindPythonConnector(
            configs.get("AnyScan.yaml"),
            output_dir=component_dir,
            output_prefix=f"y90_liver_{component}",
            target_photons_per_projection=1_000_000,
        )
        connector.configure_acquisition(geometry)
        connector.configure_voxel_phantom(
            source=source,
            mu_map=density,
            voxel_size_mm=VOXEL_MM,
            scoring_routine=ScoringRoutine.SCATTWIN,
            mu_map_type="density",
        )
        connector.add_runtime_switch("RR", 731 if component == "eb" else 947)
        y90.configure_y90_simind(
            connector,
            component=component,
            min_energy_kev=60.0,
            window_low_kev=(WINDOW_KEV[0],),
            window_high_kev=(WINDOW_KEV[1],),
            collimator="ma-mlegp",
        )
        connector.set_activity(act_mbq, 20.0)
        return connector.run()

    result = y90.run_y90_two_component(
        simulate,
        activity,
        density,
        (VOXEL_MM,) * 3,
        total_activity_mbq=100.0,
        window_kev=WINDOW_KEV,
        min_energy_kev=60.0,
        num_directions=24,
        max_wepl_cm=1.2,
        max_physical_cm=5.0,
    )
    key = "tot_w1"
    eb = np.asarray(result.eb_outputs[key].projection, dtype=float)[0]
    ib = np.asarray(result.ib_outputs[key].projection, dtype=float)[0]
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
    print(f"EB transported activity scale: {result.maps.eb_activity_scale:.4f}")
    print(
        f"IB spectrum-yield share before tissue scaling: {result.maps.ib_fraction:.4%}"
    )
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
