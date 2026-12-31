Y-90 effective attenuation energy
=================================

Y-90 is a pure beta emitter: its 75–225 keV imaging window captures a broad
bremsstrahlung and scatter continuum with no photopeak, so a single 150 keV
attenuation map is only an approximation. This example compares a 150 keV map
with an attenuation map weighted by a simulated detected Y-90 spectrum.

Requires the restricted data from :doc:`/datasets`, SIMIND with ``y90.isd``, SIRF, NumPy,
Matplotlib, ``pydicom`` and ``nibabel``. Allow about 11–18 minutes for the
24-view list-mode spectrum simulation.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.real_data.plot_17_y90_effective_energy

Source: :download:`plot_17_y90_effective_energy.py </examples/real_data/plot_17_y90_effective_energy.py>`.

Simulation setup
----------------

- **Source**: synthetic 4:1 hot sphere (radius 12.449 mm) in a 40 mm radius
  liver-HU region (``-200 <= HU <= 80``) built on the resampled Y-90 CT grid
  with ``hu_to_density_schneider``.
- **SIMIND run**: ``AnyScan.yaml``, ``ma-mlegp`` collimator, ``/FI:y90``,
  ``/OU:11`` list-mode output (Index 84 = 2), 75–225 keV window, 24 views over
  360° (300 mm circular orbit, 128 × 128 bins at 4.2578 mm, 40 s/view,
  160.8 MBq, ``quantization_scale=0.05``).

.. figure:: /_static/examples/y90_effective_energy/detected_spectrum.png
   :alt: Simulated list-mode detected Y-90 spectrum with the imaging window
   :width: 100%

   Figure 1. Simulated list-mode detected spectrum; shading marks the
   75–225 keV imaging window.

.. figure:: /_static/examples/y90_effective_energy/attenuation_maps.png
   :alt: Attenuation at 150 keV, spectrum-weighted attenuation and difference
   :width: 100%

   Figure 2. Attenuation at 150 keV, spectrum-weighted attenuation and their
   difference (``weighted - 150 keV``).

Results
-------

Within the 75–225 keV window, the spectrum-weighted mean energy is **125.6 keV**.
Over the body mask (``HU > -400``), the spectrum-weighted attenuation map is
higher than the 150 keV map by a median ratio of **1.084** (+8.4%), with a
mean difference of **0.01373 cm⁻¹** (maximum **0.04273 cm⁻¹**). The weighted
map uses one global detected spectrum for the whole object and does not model
spatial variation in the energy spectrum.
