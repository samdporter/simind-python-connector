Monte Carlo scatter correction in OSEM
======================================

Compare uncorrected SIRF OSEM against OSEM with a SIMIND scatter estimate
refreshed from the current image between passes. Requires SIMIND, SIRF, NumPy,
Matplotlib and ``phantomgen``. See the :ref:`shared setup <shared-nema>` for the
phantom, acquisition geometry and shared expectation cache; once cached, this
run takes about 32 minutes.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.mc_scatter.plot_11_mc_scatter_osem

Source: :download:`plot_11_mc_scatter_osem.py </examples/mc_scatter/plot_11_mc_scatter_osem.py>`.

Setup
-----

- **Fast model**: SPECTUB with attenuation and no PSF or scatter.
- **Schedule**: 6 subsets, 4 passes × 12 subiterations (8 full iterations);
  3 scatter updates refreshed between passes.
- **Scatter estimate**: ``ScatterCorrection`` with
  ``smoothing_fwhm_bins=3.0``, ``smooth_across_views=True``, ``damping=0.5``
  from a zero initial additive term, and ``1/40`` of the expectation history
  budget (``0.1 * QUANTIZATION_SCALE``, ``histories=1``, 8 MPI processes).
- **Normalisation**: ``reference_normaliser(full_model, method="sum")`` scales
  PENETRATE ``geom_coll_primary`` to the fast model's forward projection.

See :doc:`/reconstruction` and :doc:`/normalisation` for the update loop and
scaling details.

.. figure:: /_static/examples/mc_scatter_osem/reconstructions.png
   :alt: Truth, uncorrected OSEM and SIMIND-scatter OSEM slices
   :width: 100%

   Figure 1. Mean uncorrected and scatter-corrected reconstructions beside the
   truth.

.. figure:: /_static/examples/mc_scatter_osem/recovery.png
   :alt: Contrast recovery bars for truth, uncorrected and scatter-corrected OSEM
   :width: 100%

   Figure 2. Hot-sphere contrast recovery; error bars show standard error over
   three Poisson realisations.

Results
-------

.. list-table::
   :header-rows: 1

   * - Arm
     - 17 mm
     - 22 mm
     - 28 mm
     - 37 mm
     - Background CoV
   * - Truth
     - 0.44
     - 0.51
     - 0.63
     - 0.66
     - 0.38
   * - No scatter correction
     - 0.33
     - 0.38
     - 0.49
     - 0.54
     - 0.64
   * - SIMIND scatter
     - 0.36
     - 0.43
     - 0.56
     - 0.61
     - 0.69

Scatter correction raises contrast recovery across all four hot spheres while
background CoV increases from 0.64 to 0.69.
