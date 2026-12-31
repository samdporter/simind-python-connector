"""Y-90 bremsstrahlung: photons from SIMIND, distances from the package.

Needs SIMIND's data folder (``SMC_DIR``), but does not run SIMIND.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from simind_python_connector import isd_calculator, physics


output_dir = Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output")) / "y90_emission"
output_dir.mkdir(parents=True, exist_ok=True)

# Lim et al. (2018), Table 2, water: photons / keV / decay.
LIM_KEV = np.array([50, 100, 150, 200, 500, 1000])
LIM_EB = np.array([3.67e-4, 1.22e-4, 6.15e-5, 3.69e-5, 5.13e-6, 5.07e-7])
LIM_TOTAL = np.array([4.66e-4, 1.66e-4, 8.85e-5, 5.55e-5, 1.01e-5, 1.55e-6])

simind_file = Path(os.environ["SMC_DIR"]) / "y90.isd"
simind_kev, simind_photons = np.loadtxt(simind_file, skiprows=1).T
y90 = isd_calculator.calculate(
    "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
)
energy_kev = y90.eb.energies_kev + 5  # centres of 10 keV bins
photons = (y90.eb.yields_per_decay + y90.ib.yields_per_decay) / 10
eb_share = 100 * y90.eb.yields_per_decay
eb_share /= y90.eb.yields_per_decay + y90.ib.yields_per_decay
cdf = y90.range_cdf
print("SIMIND / Lim:", np.interp(LIM_KEV, simind_kev, simind_photons) / LIM_TOTAL)
package = np.exp(np.interp(np.log(LIM_KEV), np.log(energy_kev), np.log(photons)))
print("Package / Lim:", package / LIM_TOTAL)
print("EB share (%):", np.interp(LIM_KEV, energy_kev, eb_share))
print("Lim EB share (%):", 100 * LIM_EB / LIM_TOTAL)
print(
    "Within 1-10 mm (%):",
    100 * np.interp(np.arange(0.1, 1.05, 0.1), *vars(cdf).values()),
)

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
axes[0].loglog(energy_kev, photons, label="This package")
axes[0].plot(LIM_KEV, LIM_TOTAL, "x", label="Lim et al. (2018)")
axes[0].plot(simind_kev, simind_photons, label="SIMIND y90.isd", zorder=1)
axes[0].set(title="Photons per decay", ylabel="Photons per keV per decay")
axes[0].set_ylim(5e-9, 2e-3)
axes[1].semilogx(energy_kev, eb_share, label="This package")
axes[1].plot(LIM_KEV, 100 * LIM_EB / LIM_TOTAL, "x", label="Lim et al. (2018)")
axes[1].set(title="Share that is external bremsstrahlung", ylabel="%", ylim=(0, 100))
for ax in axes:
    ax.set(xlabel="Photon energy (keV)", xlim=(30, 2300))
    ax.set_xticks([50, 100, 200, 500, 1000, 2000], [50, 100, 200, 500, 1000, 2000])
    ax.minorticks_off()
    ax.legend(loc="lower left", frameon=False)
fig.savefig(output_dir / "y90_spectrum.png", dpi=110)

VOXEL_MM = 0.5
point = np.zeros((49, 49, 49))
point[24, 24, 24] = 1
emission = physics.move_emission(
    point, np.ones_like(point), [VOXEL_MM] * 3, cdf, num_directions=1024
)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
edge = 24.5 * VOXEL_MM
image = axes[0].imshow(
    np.maximum(emission.sum(axis=0) / VOXEL_MM**2, 1e-5),
    cmap="magma",
    norm=LogNorm(1e-5, 1),
    extent=(-edge, edge, -edge, edge),
)
fig.colorbar(image, ax=axes[0], label="Fraction of photons per mm²")
axes[0].set(title="Point source in water", xlabel="mm", ylabel="mm")
axes[1].plot(10 * cdf.r_water_cm, 100 * cdf.cdf)
axes[1].set(title="Emitted within distance", xlabel="Distance (mm)", ylabel="%")
axes[1].set(xlim=(0, 10.3), ylim=(0, 104))
fig.savefig(output_dir / "y90_distance.png", dpi=110)
