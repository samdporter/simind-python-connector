Normalising the Monte Carlo scatter
===================================

Compare five ways to scale a SIMIND scatter estimate to projection counts across
three paired Poisson realisations (6 subsets, 8 iterations, 3 updates every 12
subiterations, ``smoothing_fwhm_bins=3.0``, ``smooth_across_views=True``,
``damping=0.5``, ``1/40`` history budget):

- **Known activity**: pass total phantom activity and time per view via Index 25
  (no scale factor).
- **Reference, sum**: scale ``geom_coll_primary`` to the fast SPECTUB
  projection by the ratio of sums (``reference_normaliser(..., method="sum")``).
- **Reference, trimmed**: scale ``geom_coll_primary`` by a trimmed mean of bin
  ratios (``method="trimmed"``).
- **Dewaraja, global**: scale ``all_interactions`` to measured projection totals
  (``measured_normaliser(measured)``).
- **Dewaraja, pixel-wise**: smooth simulated scatter and total, multiply
  measured counts by their ratio, and smooth again
  (``ScatterCorrection(..., measured=measured)``).

Requires SIMIND, SIRF, NumPy, Matplotlib and ``phantomgen``. See the
:ref:`shared setup <shared-nema>` and :doc:`/normalisation`; allow about three hours
after the shared expectation is cached.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.mc_scatter.plot_12_scatter_normalisation

Source: :download:`plot_12_scatter_normalisation.py </examples/mc_scatter/plot_12_scatter_normalisation.py>`.

.. figure:: /_static/examples/scatter_normalisation/scale_scatter.png
   :alt: Scale factor and raw scatter sum across updates for the five normalisations
   :width: 100%

   Figure 1. Projector scale factor and raw scatter sum at each update. Known
   activity uses Index 25 and applies no scale factor. ``Dewaraja, global`` and
   ``Dewaraja, pixel-wise`` plot the same scale-factor curve because both pass
   ``measured_normaliser(measured)`` to ``SimindProjector``; in the pixel-wise
   ratio :math:`Y \cdot G(S^{\mathrm{SIM}}) / G(T^{\mathrm{SIM}})`, that scalar
   cancels completely.

.. figure:: /_static/examples/scatter_normalisation/recovery.png
   :alt: Contrast recovery bars for Truth, No correction and the five normalisation methods
   :width: 100%

   Figure 2. Hot-sphere contrast recovery for Truth, No correction and the five
   normalisation methods; error bars show standard error over three Poisson
   realisations.

Raw scatter sums are the normalised, undamped per-update scatter estimates
:math:`E_k = 2 D_k - D_{k-1}` at update 3, averaged over the three realisations
(inverted from the ``damping=0.5`` recurrence starting at :math:`D_0 = 0`).

.. list-table::
   :header-rows: 1

   * - Method
     - Raw scatter sum (update 3)
     - Reconstructed total / truth
   * - True scatter / Truth
     - 5.703e5
     - 1.00
   * - No correction
     - —
     - 1.41
   * - Known activity
     - 5.686e5
     - 1.05
   * - Reference, sum
     - 5.915e5
     - 1.01
   * - Reference, trimmed
     - 5.968e5
     - 1.00
   * - Dewaraja, global
     - 5.730e5
     - 1.05
   * - Dewaraja, pixel-wise
     - 5.695e5
     - 1.05

All five methods improve hot-sphere recovery over no correction. Matching the
true scatter sum alone does not establish spatial accuracy: the reference
methods reach total-activity ratios of 1.00–1.01 despite slightly higher raw
scatter sums, whereas known activity and both Dewaraja variants reconstruct to
1.05.
