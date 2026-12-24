Y-90 emission model
===================

SIMIND's ``y90.isd`` supplies the photons. The package decides where they are
emitted: external bremsstrahlung (EB) up to about 1 cm from the decay, along the
beta track, and internal bremsstrahlung (IB) at the decay.

Download the script: :download:`plot_08_y90_emission.py
</examples/getting_started/plot_08_y90_emission.py>`.

.. figure:: /_static/examples/y90_emission/y90_spectrum.png
   :alt: Y-90 photons per decay in SIMIND and Lim et al., and the share that is external bremsstrahlung
   :width: 100%

   Photons per decay in water, and the share that is EB.

SIMIND's file contains EB, IB and the 511 keV photons from rare positron decays,
which add less than 1% to the counts at 75–225 keV.

.. list-table::
   :header-rows: 1

   * - Energy (keV)
     - 50
     - 100
     - 150
     - 200
     - 500
     - 1000
   * - SIMIND photons / Lim et al.
     - 0.90
     - 0.91
     - 0.88
     - 0.82
     - 0.67
     - 0.79
   * - EB share, package (%)
     - 81
     - 77
     - 74
     - 72
     - 60
     - 43
   * - EB share, Lim et al. (%)
     - 79
     - 73
     - 69
     - 66
     - 51
     - 33

.. figure:: /_static/examples/y90_emission/y90_distance.png
   :alt: Emission around a point source, and the percentage emitted within each distance for the package and GATE
   :width: 100%

   Where EB photons are emitted. GATE places them slightly closer to the decay:
   86% within 4 mm, against 79% here.

Distances and EB share come from the Y-90 beta spectrum, Geant4 results for single
electron energies in water, and Knipp-Uhlenbeck-Bloch theory for IB. Distances
scale with tissue density, and bone emits more EB, following Lim et al.

Published values: `Lim et al. (2018)
<https://doi.org/10.1088/1361-6560/aac1ad>`_, Table 2, and the `GATE fastY90 source
<https://github.com/OpenGATE/Gate/blob/f53b44fa4c45e0a22064f9a122d7847f9eb52b1b/source/physics/src/GateSourceFastY90Tables.cc>`_.
