"""Y-90 bremsstrahlung: photons from SIMIND, emission distances from the connector.

SIMIND's ``y90.isd`` sets how many photons are emitted. The connector splits them
into external (EB) and internal (IB) bremsstrahlung and moves the EB part away
from the decay. Compare each step with published values. Needs SIMIND's data
files, but does not run SIMIND.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from simind_python_connector import isd_calculator, physics, y90


output_dir = Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output")) / "y90_emission"
output_dir.mkdir(parents=True, exist_ok=True)

# Lim et al. (2018), Table 2, water: photons / keV / decay.
LIM_KEV = np.array([50.0, 100.0, 150.0, 200.0, 500.0, 1000.0])
LIM_EB = np.array([3.67e-4, 1.22e-4, 6.15e-5, 3.69e-5, 5.13e-6, 5.07e-7])
LIM_TOTAL = np.array([4.66e-4, 1.66e-4, 8.85e-5, 5.55e-5, 1.01e-5, 1.55e-6])

# GATE fastY90 source, water (GateSourceFastY90Tables.cc): fraction of EB photons
# above 30 keV emitted within 1, 2, ... 10 mm.
GATE_MM = np.arange(1, 11)
GATE_WITHIN = [0.273, 0.527, 0.722, 0.855, 0.938, 0.979, 0.995, 0.999, 1.0, 1.0]

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

# 1. Photons per decay (SIMIND) and the EB share (calculated)
simind = y90.build_y90_spectrum("ebib")
width = simind.bin_width_kev
energy_kev = simind.energies_kev + width / 2
simind_per_kev = simind.total_yield / width
eb_share = simind.eb_yield / simind.total_yield

table = isd_calculator.calculate(
    "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
)
calculated_kev = table.eb_spectrum_kev + table.bin_width_kev / 2
calculated = table.eb_photons_per_decay + table.ib_photons_per_decay
calculated_per_kev = calculated / table.bin_width_kev


def at_lim(kev, per_kev):
    """Interpolate a spectrum at the energies of Lim et al."""
    keep = per_kev > 0
    return np.exp(np.interp(np.log(LIM_KEV), np.log(kev[keep]), np.log(per_kev[keep])))


print("Energy (keV):         ", LIM_KEV)
print(
    "SIMIND / Lim:         ",
    np.round(at_lim(energy_kev, simind_per_kev) / LIM_TOTAL, 2),
)
print(
    "isd_calculator / Lim: ",
    np.round(at_lim(calculated_kev, calculated_per_kev) / LIM_TOTAL, 2),
)
print(
    "EB share (%):         ", np.round(100 * np.interp(LIM_KEV, energy_kev, eb_share))
)
print("EB share, Lim (%):    ", np.round(100 * LIM_EB / LIM_TOTAL))

fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
ax = axes[0]
ax.loglog(energy_kev, simind_per_kev, color=BLUE, label="SIMIND y90.isd (used)")
ax.loglog(calculated_kev, calculated_per_kev, "--", color=GREY, label="isd_calculator")
ax.plot(LIM_KEV, LIM_TOTAL, "x", color=ORANGE, label="Lim et al. (2018)")
ax.set(title="Photons per decay, EB + IB", ylabel="Photons per keV per decay")
ax.set(ylim=(1e-8, 1e-3))
ax.legend(loc="lower left")
ax = axes[1]
ax.semilogx(energy_kev, 100 * eb_share, color=BLUE, label="This package")
ax.plot(LIM_KEV, 100 * LIM_EB / LIM_TOTAL, "x", color=ORANGE, label="Lim et al. (2018)")
ax.set(title="Share that is EB", ylabel="EB / (EB + IB) (%)", ylim=(0, 100))
ax.legend(loc="lower left")
ticks = [50, 100, 200, 500, 1000, 2000]
for ax in axes:
    ax.set(xlabel="Photon energy (keV)", xlim=(30, 2300))
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
fig.savefig(output_dir / "y90_spectrum.png", dpi=110)
plt.close(fig)

# 2. Distance from the decay to the emitted photon
cdf = table.eb_range_cdf
within = np.interp(GATE_MM / 10.0, cdf.r_water_cm, cdf.cdf)
print("distance (mm)  package  GATE")
for distance, ours, gate in zip(GATE_MM, within, GATE_WITHIN):
    print(f"{distance:13d} {ours:8.1%} {gate:6.1%}")

fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
ax.plot(cdf.r_water_cm * 10, 100 * cdf.cdf, color=BLUE, label="This package")
ax.plot(
    GATE_MM,
    100 * np.array(GATE_WITHIN),
    "o",
    mfc="none",
    color=GREY,
    label="GATE fastY90",
)
ax.set(xlabel="Distance from the decay (mm)", xlim=(0, 10.3), ylim=(0, 104))
ax.set(ylabel="EB photons emitted within distance (%)")
ax.legend(loc="lower right")
fig.savefig(output_dir / "y90_distance.png", dpi=110)
plt.close(fig)

# 3. A point source in water: the connector moves EB; IB stays at the decay.
VOXEL_MM = 0.5
point = np.zeros((49, 49, 49))
point[24, 24, 24] = 1.0
moved, _ = physics.apply_isotropic_wepl_transport(
    point, np.ones_like(point), (VOXEL_MM,) * 3, cdf, num_directions=1024
)

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
half_width = point.shape[0] * VOXEL_MM / 2
for ax, volume, title in (
    (axes[0], moved, "EB: emitted along the beta track"),
    (axes[1], point, "IB: emitted at the decay"),
):
    view = volume.sum(axis=0) / volume.sum() / VOXEL_MM**2
    image = ax.imshow(
        np.maximum(view, 1e-5),
        cmap="magma",
        norm=LogNorm(1e-5, 1),
        extent=(-half_width, half_width) * 2,
    )
    ax.set(title=title, xlabel="Distance from the decay (mm)")
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_yticks([-10, -5, 0, 5, 10])
axes[0].set_ylabel("Distance from the decay (mm)")
fig.colorbar(image, ax=axes, label="Fraction of photons per mm²")
fig.savefig(output_dir / "y90_point_source.png", dpi=110)
plt.close(fig)
