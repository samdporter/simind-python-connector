Y-90 emission-range benchmark
=============================

This compares the packaged external-bremsstrahlung emission radius in water
with the published GATE fastY90 6 mm bound.

.. list-table:: External-bremsstrahlung emission displacement in water
   :header-rows: 1

   * - Calculation
     - Fraction within 6 mm
   * - Packaged normalized CDF
     - 94.03%
   * - 61³ point-source grid, 1 mm voxels, 32 transport directions
     - 93.62%
   * - GATE fastY90 model bound
     - >95%

Both package calculations fall below the GATE fastY90 guide's
`>95% within 6 mm bound <https://gate.uca.fr/medias/fichier/gate-usersguidev7-2_1595341343803-pdf?ID_FICHE=72603&INLINE=FALSE#page=95>`_.
`Rong et al. <https://doi.org/10.1118/1.3700174>`_ document the
SIMIND table provenance, and `Rault et al. <https://doi.org/10.1118/1.3431998>`_
describe GATE's distance-PDF method. This is a cross-model check against a
rounded bound, not independent measurement validation, and covers
energy-integrated external bremsstrahlung only (no internal bremsstrahlung,
attenuation, or detector response).

Download the script:
:download:`benchmark_y90_emission_range.py <../../scripts/benchmark_y90_emission_range.py>`.

Run from the repository root with ``python scripts/benchmark_y90_emission_range.py``.
