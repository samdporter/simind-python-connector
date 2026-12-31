Y-90 emission model
===================

SIMIND's ``y90.isd`` supplies the photons. The package decides where they are
emitted: external bremsstrahlung (EB) up to about 1 cm from the decay, along the
beta track, and internal bremsstrahlung (IB) at the decay.

Download the script: :download:`plot_08_y90_emission.py
</examples/getting_started/plot_08_y90_emission.py>`.

.. figure:: /_static/examples/y90_emission/y90_spectrum.png
   :alt: Y-90 photons per decay in SIMIND, and the share that is external bremsstrahlung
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
   * - EB share (%)
     - 81
     - 77
     - 74
     - 72
     - 60
     - 43

.. figure:: /_static/examples/y90_emission/y90_distance.png
   :alt: Emission around a point source, and the percentage emitted within each distance
   :width: 100%

   Where EB photons are emitted in water: 79% within 4 mm of the decay.

Distances and EB share come from the Y-90 beta spectrum, Geant4 results for single
electron energies in water, and Knipp-Uhlenbeck-Bloch theory for IB. Distances
scale with tissue density. The extra EB in bone follows `Lim et al. (2018)
<https://doi.org/10.1088/1361-6560/aac1ad>`_.
