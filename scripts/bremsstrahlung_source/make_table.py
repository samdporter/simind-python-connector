"""Build the packaged electron bremsstrahlung table from Geant4 runs.

1. Build ``brem.cc`` with CMake.
2. For each electron energy ``E`` below, run ``./brem -src mono -E <E>
   -mat G4_WATER -phys opt4 -cut 10 -split 50 -seed <E> -n <electrons>
   -o <folder>/e<E>``, with 1000000 electrons, or 4000000 up to 250 keV.
3. ``python make_table.py <folder>`` updates ``data/bremsstrahlung.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np

from simind_python_connector.isd_calculator import csda_range_cm


TABLE = (
    Path(__file__).resolve().parents[2]
    / "simind_python_connector"
    / "data"
    / "bremsstrahlung.json"
)
ELECTRON_KEV = [50, 80, 120, 180, 250, 350, 500, 700, 950, 1250, 1600, 2000, 2400]
FRACTION_EDGES = np.r_[0.01, 0.02, 0.035, 0.05, 0.075, np.linspace(0.1, 1.0, 19)]
DISTANCE = np.linspace(0.0, 1.2, 61)


def main():
    folder = Path(sys.argv[1])
    spectra, within = [], []
    for kev in ELECTRON_KEV:
        run = folder / f"e{kev}"
        electrons = json.loads(run.with_suffix(".json").read_text())["N"]
        photons = np.fromfile(f"{run}.E.bin").reshape(-1, 2400).sum(axis=0)
        total = np.r_[0.0, np.cumsum(photons)] / electrons
        steps = np.diff(np.interp(FRACTION_EDGES * kev, np.arange(2401), total))
        spectra.append(steps / np.diff(np.log(FRACTION_EDGES)) / kev)
        # 10 keV by 0.1 mm bins; photons above 30 keV.
        radii = np.fromfile(f"{run}.R.bin").reshape(240, 400)[3:].sum(axis=0)
        cdf = np.r_[0.0, np.cumsum(radii)] / radii.sum()
        r_cm = DISTANCE * csda_range_cm(kev)
        within.append(np.interp(r_cm, 0.01 * np.arange(401), cdf))
    centres = np.sqrt(FRACTION_EDGES[1:] * FRACTION_EDGES[:-1])

    table = json.loads(TABLE.read_text())
    table["electron_kev"] = ELECTRON_KEV
    table["photon_energy_fraction"] = [round(float(u), 5) for u in centres] + [1.0]
    table["photons"] = [[float(f"{y:.4g}") for y in row] + [0.0] for row in spectra]
    table["distance_fraction"] = [round(float(x), 3) for x in DISTANCE]
    table["emitted_within_distance"] = [
        [round(float(f), 5) for f in row] for row in within
    ]
    TABLE.write_text(json.dumps(table) + "\n")


if __name__ == "__main__":
    main()
