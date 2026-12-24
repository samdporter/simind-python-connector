"""Calculate bremsstrahlung for any ``beta-`` emitter from its beta branches.

Gives the external (EB) and internal (IB) bremsstrahlung spectra per decay, and
how far from the decay EB photons are emitted in water. Write the spectra as a
SIMIND ``.isd`` file, or pass the table to
:func:`~simind_python_connector.physics.build_bremsstrahlung_components`::

    from simind_python_connector import isd_calculator

    p32 = isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16)
    p32.write_isd("p32_brems.isd")

or from the command line::

    python -m simind_python_connector.isd_calculator p32 --daughter-z 16 \\
        --branch 1710.7 1.0 --output p32_brems.isd

EB combines a packaged Geant4 table of single electron energies in water with the
beta spectrum. IB follows Knipp-Uhlenbeck-Bloch theory without Coulomb or detour
corrections. Gamma rays and characteristic X-rays are not included.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from simind_python_connector.data import data_path
from simind_python_connector.physics import (
    BremsstrahlungTable,
    RadialRangeCDF,
    TissueYieldModel,
)


_ALPHA = 1 / 137.035999
_ELECTRON_KEV = 510.99895
_FIRST_KEV = 30.0
_BIN_KEV = 10.0


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    with data_path("bremsstrahlung.json").open("r", encoding="utf-8") as stream:
        return json.load(stream)


def csda_range_cm(energy_kev: Any) -> np.ndarray:
    """Return the approximate electron range in water (Katz and Penfold)."""
    mev = np.maximum(np.asarray(energy_kev, dtype=np.float64), 1.0) / 1000.0
    return 0.412 * mev ** (1.265 - 0.0954 * np.log(mev))


def _log_gamma(z: np.ndarray) -> np.ndarray:
    """Return the real part of log gamma for complex ``z`` (Stirling series)."""
    shifted = z + 8.0
    result = (shifted - 0.5) * np.log(shifted) - shifted + 0.5 * np.log(2.0 * np.pi)
    result += 1.0 / (12.0 * shifted) - 1.0 / (360.0 * shifted**3)
    return np.real(result - sum(np.log(z + k) for k in range(8)))


def beta_spectrum(
    branches: Sequence[tuple[float, float]],
    daughter_z: int,
    *,
    unique_first_forbidden: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return beta energies (keV) and betas per keV per decay.

    ``branches`` lists ``(maximum beta energy in keV, betas per decay)``. Set
    ``unique_first_forbidden`` for transitions such as Y-90 and Sr-89; other
    transitions use the allowed shape.
    """
    if not branches:
        raise ValueError("branches must not be empty")
    if not 1 <= daughter_z <= 100:
        raise ValueError(f"daughter_z must be between 1 and 100, got {daughter_z!r}")
    highest = _data()["electron_kev"][-1]
    for endpoint, intensity in branches:
        if not _FIRST_KEV < endpoint <= highest:
            raise ValueError(
                f"maximum beta energy must be in ({_FIRST_KEV:.0f}, {highest:.0f}] "
                f"keV, got {endpoint!r}"
            )
        if not (math.isfinite(intensity) and intensity >= 0.0):
            raise ValueError(f"betas per decay must be >= 0, got {intensity!r}")

    energy = np.arange(0.5, max(endpoint for endpoint, _ in branches), 1.0)
    w = 1.0 + energy / _ELECTRON_KEV
    p = np.sqrt(w**2 - 1.0)
    # Coulomb functions of the daughter nucleus; A is close to 2.3 Z and the
    # result depends on it only through the nuclear radius.
    nu = _ALPHA * daughter_z * w / p
    radius = 1.2 * (2.3 * daughter_z) ** (1.0 / 3.0) / 386.159

    def coulomb(k: int) -> tuple[float, np.ndarray]:
        g = math.sqrt(k**2 - (_ALPHA * daughter_z) ** 2)
        return g, (g - k) * np.log(2.0 * p * radius) + _log_gamma(
            g + 1j * nu
        ) - math.lgamma(2.0 * g + 1.0)

    g1, c1 = coulomb(1)
    g2, c2 = coulomb(2)
    fermi = 2.0 * (1.0 + g1) * np.exp(2.0 * c1 + np.pi * nu)
    lambda2 = 72.0 * (2.0 + g2) / (1.0 + g1) * np.exp(2.0 * (c2 - c1))
    betas = np.zeros_like(energy)
    for endpoint, intensity in branches:
        q = np.maximum(endpoint - energy, 0.0) / _ELECTRON_KEV
        shape = fermi * p * w * q**2
        if unique_first_forbidden:
            shape = shape * (q**2 + lambda2 * p**2)
        betas += intensity * shape / shape.sum()
    return energy, betas


def _external(
    energy: np.ndarray, betas: np.ndarray, photon_kev: np.ndarray, r_cm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return EB photons per keV per decay and the distance CDF in water."""
    data = _data()
    nodes = np.array(data["electron_kev"])
    fraction = np.array(data["photon_energy_fraction"])
    # Photons per electron, times photon energy, divided by electron energy.
    spectra = np.array(data["photons"])
    distance = np.array(data["distance_fraction"])
    cumulative = np.array(data["emitted_within_distance"])

    photons = np.zeros_like(photon_kev)
    within = np.zeros_like(r_cm)
    keep = (energy > photon_kev[0]) & (betas > 0.0)
    for t, weight in zip(energy[keep], betas[keep]):
        i = int(np.clip(np.searchsorted(nodes, t) - 1, 0, nodes.size - 2))
        a = np.clip(np.log(t / nodes[i]) / np.log(nodes[i + 1] / nodes[i]), 0.0, 1.0)
        spectrum = (1.0 - a) * spectra[i] + a * spectra[i + 1]
        emitted = np.interp(photon_kev / t, fraction, spectrum, right=0.0)
        emitted *= weight * t / photon_kev
        photons += emitted
        radial = (1.0 - a) * cumulative[i] + a * cumulative[i + 1]
        within += emitted.sum() * np.interp(r_cm / csda_range_cm(t), distance, radial)
    return photons, within / photons.sum()


def _internal(
    energy: np.ndarray, betas: np.ndarray, photon_kev: np.ndarray
) -> np.ndarray:
    """Return IB photons per keV per decay (Knipp-Uhlenbeck-Bloch)."""
    photons = np.zeros_like(photon_kev)
    k = photon_kev / _ELECTRON_KEV
    for t, weight in zip(energy, betas):
        w = 1.0 + t / _ELECTRON_KEV
        p = math.sqrt(w**2 - 1.0)
        emitted = w - k > 1.0
        after = w - k[emitted]
        p_after = np.sqrt(after**2 - 1.0)
        photons[emitted] += (
            weight
            * _ALPHA
            / (np.pi * k[emitted] * p)
            * ((w**2 + after**2) / w * np.log(after + p_after) - 2.0 * p_after)
        )
    return photons / _ELECTRON_KEV


def calculate(
    name: str,
    branches: Sequence[tuple[float, float]],
    daughter_z: int,
    *,
    unique_first_forbidden: bool = False,
) -> BremsstrahlungTable:
    """Calculate EB and IB per decay in water, and the EB emission distances.

    Args:
        name: Name of the table and of the spectra built from it.
        branches: ``(maximum beta energy in keV, betas per decay)`` pairs. The
            highest supported energy is 2400 keV.
        daughter_z: Atomic number of the daughter nucleus.
        unique_first_forbidden: Beta shape, see :func:`beta_spectrum`.

    Returns:
        Spectra in 10 keV bins from 30 keV, labelled by their lower edge.
    """
    energy, betas = beta_spectrum(
        branches, daughter_z, unique_first_forbidden=unique_first_forbidden
    )
    bins = math.ceil((energy[-1] - _FIRST_KEV) / _BIN_KEV)
    photon_kev = _FIRST_KEV + 0.5 + np.arange(bins * int(_BIN_KEV))
    r_cm = np.linspace(0.0, float(csda_range_cm(energy[-1])), 61)
    eb, cdf = _external(energy, betas, photon_kev, r_cm)
    ib = _internal(energy, betas, photon_kev)
    eb, ib = (values.reshape(bins, -1).sum(axis=1) for values in (eb, ib))
    cdf[-1] = 1.0
    energies = _FIRST_KEV + _BIN_KEV * np.arange(bins)
    tissue = _data()["tissue_eb_yield"]
    return BremsstrahlungTable(
        name=name,
        eb_spectrum_kev=energies,
        eb_photons_per_decay=eb,
        ib_fraction_knots_kev=energies,
        ib_fraction_values=np.divide(
            ib, eb + ib, out=np.ones_like(ib), where=eb + ib > 0.0
        ),
        ib_photons_per_decay=ib,
        eb_range_cdf=RadialRangeCDF(
            r_cm, np.clip(cdf, 0.0, 1.0), f"{name}_eb_range_water"
        ),
        eb_yield_model=TissueYieldModel(
            name="tissue_eb_yield",
            density_g_cm3=np.array(tissue["density_g_cm3"]),
            density_multiplier=np.array(tissue["density_multiplier"]),
            hu_knots=np.array(tissue["hu_with_adipose"]),
            hu_multiplier=np.array(tissue["hu_with_adipose_multiplier"]),
        ),
        bin_width_kev=_BIN_KEV,
        references=dict(_data()["references"]),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Write a ``.isd`` file from the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m simind_python_connector.isd_calculator",
        description="Write the bremsstrahlung of a beta- emitter as a SIMIND .isd file",
    )
    parser.add_argument("name")
    parser.add_argument("--daughter-z", type=int, required=True)
    parser.add_argument(
        "--branch",
        nargs=2,
        type=float,
        action="append",
        required=True,
        metavar=("MAX_KEV", "PER_DECAY"),
        help="maximum beta energy and betas per decay; repeat for each branch",
    )
    parser.add_argument("--unique-first-forbidden", action="store_true")
    parser.add_argument("--component", choices=("ebib", "eb", "ib"), default="ebib")
    parser.add_argument("--output", type=Path, help="default: <name>_brems.isd")
    args = parser.parse_args(argv)
    table = calculate(
        args.name,
        [tuple(branch) for branch in args.branch],
        args.daughter_z,
        unique_first_forbidden=args.unique_first_forbidden,
    )
    output = args.output or Path(f"{args.name}_brems.isd")
    print(table.write_isd(output, args.component))


if __name__ == "__main__":
    main()


__all__ = ["beta_spectrum", "calculate", "csda_range_cm", "main"]
