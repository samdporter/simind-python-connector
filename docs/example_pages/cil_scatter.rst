CIL scatter correction
======================

Add a dynamically updated SIMIND scatter estimate to a CIL ``ISTA``
reconstruction over six Kullback-Leibler subset objectives. Requires SIMIND,
SIRF, CIL, NumPy, Matplotlib and ``phantomgen``; allow about 71 minutes after
the :ref:`shared setup <shared-nema>` expectation is cached.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.cil.plot_14_cil_scatter

Source: :download:`plot_14_cil_scatter.py </examples/cil/plot_14_cil_scatter.py>`.

Setup
-----

- **Optimiser**: CIL ``ISTA`` with ``IndicatorBox(lower=0)``,
  ``step_size=1.0``, ``AdaptiveSensitivity(full_model, max_iterations=49)``
  preconditioning, and 6 staggered 10-view KL subsets via
  ``build_subset_objectives``.
- **Schedule**: 48 iterations; ``CorrectionCallback`` with
  ``UpdateSchedule(every=12, stop_at=48)`` refreshes scatter at iterations 12,
  24 and 36.
- **Scatter estimate**: ``ScatterCorrection`` with
  ``smoothing_fwhm_bins=3.0``, ``smooth_across_views=True``, ``damping=0.5``,
  ``1/40`` history budget and ``reference_normaliser(full_model)``.
- **STIR cache**: each ``SPECTUBMatrix`` calls
  ``set_keep_all_views_in_cache(False)`` to avoid shared-cache interference
  between subset models (see :doc:`/spectub_cache_interference`).

See :doc:`/reconstruction` for how ``CorrectionCallback`` updates the subset
objectives.

.. figure:: /_static/examples/cil_scatter/reconstructions.png
   :alt: Truth, uncorrected ISTA and scatter-corrected ISTA slices
   :width: 100%

   Figure 1. Truth and ISTA reconstructions without and with scatter correction.

.. figure:: /_static/examples/cil_scatter/recovery.png
   :alt: Contrast recovery bars for uncorrected and scatter-corrected ISTA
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
     - 0.32
     - 0.39
     - 0.48
     - 0.54
     - 0.62
   * - SIMIND scatter
     - 0.36
     - 0.43
     - 0.55
     - 0.61
     - 0.68

Scatter correction improves recovery across all four spheres while background
CoV rises from 0.62 to 0.68.
