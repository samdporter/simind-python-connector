"""Build ``data/bremsstrahlung.json`` from ``brem.cc``.

Run ``./brem E N FOLDER/eE`` for each energy E below, with N = 1000000 electrons
(4000000 up to 250 keV), then ``python make_table.py FOLDER``.
"""

import json
import sys
from pathlib import Path

import numpy as np

from simind_python_connector.isd_calculator import range_cm


TABLE = Path(__file__).parents[2] / "simind_python_connector/data/bremsstrahlung.json"
ELECTRON_KEV = [50, 80, 120, 180, 250, 350, 500, 700, 950, 1250, 1600, 2000, 2400]
EDGES = np.r_[0.01, 0.02, 0.035, 0.05, 0.075, np.linspace(0.1, 1.0, 19)]
DISTANCE = np.linspace(0.0, 1.2, 61)

photons, within = [], []
for kev in ELECTRON_KEV:
    run = f"{sys.argv[1]}/e{kev}"
    total = np.r_[0, np.cumsum(np.fromfile(f"{run}.E.bin"))]
    steps = np.diff(np.interp(EDGES * kev, np.arange(2401), total))
    # Photons times their energy, divided by the electron energy.
    photons.append(np.r_[steps / np.diff(np.log(EDGES)) / kev, 0])
    radii = np.fromfile(f"{run}.R.bin").reshape(240, 400)[3:].sum(axis=0)
    cdf = np.r_[0, np.cumsum(radii)] / radii.sum()
    within.append(np.interp(DISTANCE * range_cm(kev), np.arange(401) / 100, cdf))

table = {
    "electron_kev": ELECTRON_KEV,
    "photon_energy_fraction": np.r_[np.sqrt(EDGES[1:] * EDGES[:-1]), 1].round(5),
    "photons": np.round(photons, 9),
    "distance_fraction": DISTANCE.round(3),
    "emitted_within_distance": np.round(within, 5),
}
table = {key: np.asarray(value).tolist() for key, value in table.items()}
TABLE.write_text(json.dumps(table) + "\n")
