Y-90 emission model
===================

How the package describes Y-90 bremsstrahlung, compared with published values.
Requires NumPy, Matplotlib and SIMIND's data files. SIMIND itself is not run.

Download the script: :download:`plot_08_y90_emission.py
</examples/getting_started/plot_08_y90_emission.py>`.

How it works
------------

Y-90 bremsstrahlung has two parts:

- **External (EB):** the beta particle emits photons as it slows down in tissue,
  up to about 1 cm from the decay.
- **Internal (IB):** photons are emitted in the decay itself.

.. list-table::
   :header-rows: 1

   * - Step
     - Source
   * - Photon energies and photons per decay
     - SIMIND's ``y90.isd``
   * - Share of the photons that is EB
     - ``isd_calculator``
   * - Distance from the decay to EB emission
     - ``isd_calculator``, scaled by tissue density
   * - Extra EB in bone
     - Lim et al. (2018)
   * - Everything after emission
     - SIMIND

``y90.configure_y90_simind`` with ``source``, and ``y90.run_y90_two_component``,
move EB before SIMIND runs. No SIMIND ``.cpd`` file is used.

``isd_calculator`` combines the Y-90 beta spectrum with Geant4 results for single
electron energies in water, so the same calculation works for other beta
emitters. IB follows Knipp-Uhlenbeck-Bloch theory without Coulomb or detour
corrections.

Photons per decay
-----------------

.. figure:: /_static/examples/y90_emission/y90_spectrum.png
   :alt: Y-90 photons per decay from SIMIND, the calculator and Lim et al., and the share that is external bremsstrahlung
   :width: 100%

   Left: photons per decay in water. The simulation uses the solid line; the
   dashed line is a check. Right: the share of photons that is EB.

.. list-table:: Comparison with Lim et al.
   :header-rows: 1

   * - Energy (keV)
     - 50
     - 100
     - 150
     - 200
     - 500
     - 1000
   * - SIMIND photons / Lim
     - 0.90
     - 0.90
     - 0.88
     - 0.82
     - 0.67
     - 0.79
   * - Calculated photons / Lim
     - 0.72
     - 0.79
     - 0.81
     - 0.82
     - 0.81
     - 0.80
   * - EB share, package (%)
     - 81
     - 77
     - 74
     - 72
     - 60
     - 43
   * - EB share, Lim (%)
     - 79
     - 73
     - 69
     - 66
     - 51
     - 33

SIMIND's file does not say how its spectrum was made. Its size matches EB and IB
together. The spike at 511 keV (6.4 × 10⁻⁵ photons per decay) matches positron
annihilation from the rare Y-90 positron decays.

The calculated IB is about one third below Lim et al., and the cause is
not known. It affects only the EB share.

Distance from the decay
-----------------------

.. figure:: /_static/examples/y90_emission/y90_point_source.png
   :alt: Point source after moving external bremsstrahlung, and internal bremsstrahlung at the decay
   :width: 90%

   Where photons from a point source in water are emitted, summed along the
   viewing direction.

.. figure:: /_static/examples/y90_emission/y90_distance.png
   :alt: Percentage of external bremsstrahlung photons emitted within each distance, package and GATE fastY90
   :width: 60%

   EB photons emitted within each distance of the decay.

.. list-table:: EB photons emitted within each distance (%)
   :header-rows: 1

   * - Distance (mm)
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 8
   * - This package
     - 25.1
     - 47.4
     - 65.8
     - 79.7
     - 89.3
     - 95.2
     - 99.5
   * - GATE fastY90
     - 27.3
     - 52.7
     - 72.2
     - 85.5
     - 93.8
     - 97.9
     - 99.9

GATE places photons closer to the decay. Geant4's standard electron scattering
model gives nearly the same distances as GATE. The package uses the more detailed
``option4`` model, because it reproduces a known quantity better: the radius
containing 90% of the beta energy in water is 5.4 mm in `Botta et al. (2011)
<https://doi.org/10.1118/1.3586038>`_, 5.5 mm with ``option4`` and 4.8–4.9 mm
with the standard model.

One set of distances is used for all photon energies, although photons above
800 keV are emitted closer to the decay (mean 1.5 mm, against 2.5 mm overall).

Published values
----------------

- `Lim et al. (2018) <https://doi.org/10.1088/1361-6560/aac1ad>`_, Table 2.
- GATE fastY90 source, `GateSourceFastY90Tables.cc
  <https://github.com/OpenGATE/Gate/blob/f53b44fa4c45e0a22064f9a122d7847f9eb52b1b/source/physics/src/GateSourceFastY90Tables.cc>`_.
