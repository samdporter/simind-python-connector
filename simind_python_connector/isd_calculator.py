"""Bremsstrahlung of any beta emitter, from its maximum beta energies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from simind_python_connector.data import data_path
from simind_python_connector.physics import (
    EmissionComponent,
    EmissionSpectrum,
    RadialRangeCDF,
)


_ALPHA = 1 / 137.036
_ELECTRON_KEV = 511.0
_FIRST_KEV, _BIN_KEV = 30, 10


@dataclass(frozen=True)
class Bremsstrahlung:
    """External (``eb``) and internal (``ib``) bremsstrahlung per decay in water.

    ``range_cdf`` holds the distances from the decay to the external emission.
    Internal bremsstrahlung is emitted at the decay.
    """

    eb: EmissionSpectrum
    ib: EmissionSpectrum
    range_cdf: RadialRangeCDF

    def write_isd(self, path: Union[str, Path]) -> Path:
        """Write both together as a SIMIND ``.isd`` file."""
        total = self.eb.yields_per_decay + self.ib.yields_per_decay
        spectrum = EmissionSpectrum("total", self.eb.energies_kev, total, _BIN_KEV)
        return spectrum.write_isd(path)

    def components(self) -> list[EmissionComponent]:
        """Return both parts for ``physics.run_multi_component``."""
        return [
            EmissionComponent("eb", self.eb, range_cdf=self.range_cdf),
            EmissionComponent("ib", self.ib),
        ]


def _beta_spectrum(endpoint_kev, daughter_z, unique_first_forbidden, energy_kev):
    w = 1 + energy_kev / _ELECTRON_KEV
    p = np.sqrt(w**2 - 1)
    q = np.maximum(endpoint_kev - energy_kev, 0) / _ELECTRON_KEV
    z = _ALPHA * daughter_z
    coulomb = 2 * np.pi * z * w / p
    shape = p * w * q**2 * coulomb / (1 - np.exp(-coulomb))
    shape *= (w**2 * (1 + 4 * z**2) - 1) ** (np.sqrt(1 - z**2) - 1)
    if unique_first_forbidden:
        shape *= q**2 + p**2
    return shape / shape.sum()


def _internal(electron_kev, photon_kev):
    """Return photons per keV per beta (Knipp-Uhlenbeck-Bloch)."""
    w, k = 1 + electron_kev / _ELECTRON_KEV, photon_kev / _ELECTRON_KEV
    after = np.maximum(w - k, 1)
    p, p_after = np.sqrt(w**2 - 1), np.sqrt(after**2 - 1)
    shape = (w**2 + after**2) / w * np.log(after + p_after) - 2 * p_after
    return _ALPHA / (np.pi * photon_kev * p) * shape


def range_cm(electron_kev):
    """Return the approximate electron range in water (Katz and Penfold)."""
    mev = electron_kev / 1000
    return 0.412 * mev ** (1.265 - 0.0954 * np.log(mev))


def calculate(
    name: str,
    branches: Sequence[tuple[float, float]],
    daughter_z: int,
    *,
    unique_first_forbidden: bool = False,
) -> Bremsstrahlung:
    """Calculate the bremsstrahlung of a beta emitter in water.

    Args:
        name: Prefix of the spectrum names.
        branches: Maximum beta energy in keV, up to 2400, and betas per decay for
            each branch.
        daughter_z: Atomic number of the daughter.
        unique_first_forbidden: Beta shape of Y-90 and Sr-89.
    """
    table = json.loads(data_path("bremsstrahlung.json").read_text(encoding="utf-8"))
    nodes, fractions, photons, distances, within = map(np.array, table.values())
    highest = max(energy for energy, _ in branches)
    if not _FIRST_KEV < highest <= nodes[-1]:
        raise ValueError(f"maximum beta energy must be 30-2400 keV, got {highest}")

    energies = np.arange(_FIRST_KEV, highest, _BIN_KEV)
    photon_kev = energies[0] + 0.5 + np.arange(len(energies) * _BIN_KEV)
    radii = np.linspace(0, range_cm(highest), 61)
    electrons = np.arange(0.5, highest)
    betas = sum(
        intensity
        * _beta_spectrum(endpoint, daughter_z, unique_first_forbidden, electrons)
        for endpoint, intensity in branches
    )
    eb, ib, cdf = np.zeros_like(photon_kev), np.zeros_like(photon_kev), 0
    for electron_kev, beta in zip(electrons, betas):
        if electron_kev <= _FIRST_KEV:
            continue
        i = np.clip(np.searchsorted(nodes, electron_kev) - 1, 0, len(nodes) - 2)
        a = np.log(electron_kev / nodes[i]) / np.log(nodes[i + 1] / nodes[i])
        a = np.clip(a, 0, 1)
        emitted = np.interp(
            photon_kev / electron_kev,
            fractions,
            (1 - a) * photons[i] + a * photons[i + 1],
        )
        emitted *= beta * electron_kev / photon_kev
        eb += emitted
        ib += beta * _internal(electron_kev, photon_kev)
        cdf = cdf + emitted.sum() * np.interp(
            radii / range_cm(electron_kev),
            distances,
            (1 - a) * within[i] + a * within[i + 1],
        )
    eb, ib = (values.reshape(-1, _BIN_KEV).sum(axis=1) for values in (eb, ib))
    return Bremsstrahlung(
        EmissionSpectrum(f"{name}_eb", energies, eb, _BIN_KEV),
        EmissionSpectrum(f"{name}_ib", energies, ib, _BIN_KEV),
        RadialRangeCDF(radii, cdf / cdf[-1]),
    )
