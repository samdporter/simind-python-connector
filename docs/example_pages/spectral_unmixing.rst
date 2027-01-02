Joint spectral unmixing of Tc-99m and I-123
============================================

This SIRF/CIL example reconstructs Tc-99m and I-123 activity jointly from two
energy windows. It uses separate monoenergetic, unit-yield parent simulations,
calibrates a two-window response matrix, and compares fixed zero, known and
refreshed scatter estimates. The figures show one recorded 60-view rods run
(seed 42). They are illustrative output from a single Monte Carlo realisation,
not a quantitative validation or a performance benchmark.

The pilot uses monoenergetic lines at 140.5 and 159 keV with unit yield, a
MA-LEHR collimator, and no collimator resolution model. Its separate parent
simulations are summed before Poisson sampling; it does not simulate both
isotopes in one SIMIND run. These choices limit how the results transfer to
clinical spectra and scanner response. The script is configured for SIMIND v8.

Download the script: :download:`plot_16_spectral_unmixing.py
</examples/cil/plot_16_spectral_unmixing.py>`.

The script imports two local example helpers. For a repository-root run, keep
these files at the shown paths:

- :download:`examples/cil/plot_16_spectral_unmixing.py
  </examples/cil/plot_16_spectral_unmixing.py>`
- :download:`examples/_spectral.py </examples/_spectral.py>`
- :download:`examples/_spectral_evaluation.py
  </examples/_spectral_evaluation.py>`

.. figure:: /_static/examples/spectral_unmixing/matched_reconstructions.png
   :alt: Matched Tc-99m and I-123 truth and reconstructed maximum projections
   :width: 100%

   Matched truth and reconstruction views for the rods phantom. All panels use
   a common display range.

.. figure:: /_static/examples/spectral_unmixing/matched_detector_views.png
   :alt: Window 1 detector projection and sinogram from the mixed observation
   :width: 90%

   Example detector projection and corresponding sinogram from the same run.

Running the example
-------------------

The example needs SIMIND v8, SIRF, CIL and the plotting dependencies. Install
the connector plotting extra with ``pip install "simind-python-connector[examples]"``
and install SIRF and CIL separately as described in :doc:`/installation`.
There is no ``[cil]`` package extra. From the repository root, run the small
smoke mode with:

.. code-block:: bash

   python -m examples.cil.plot_16_spectral_unmixing --smoke

The full 60-view run, with ten Poisson seeds, is:

.. code-block:: bash

   python -m examples.cil.plot_16_spectral_unmixing --phantom rods --scatter all --seeds 10

Set ``SIMIND_EXAMPLES_OUTPUT`` to choose the output directory.
