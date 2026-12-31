Residual correction with SIMIND
===============================

Compare three SIRF OSEM arms over three paired Poisson realisations (6 subsets,
4 passes × 12 subiterations = 8 full iterations, 3 updates):

- **Fast only**: SPECTUB with attenuation and no PSF or scatter.
- **Fast + SIMIND scatter**: PENETRATE scatter smoothed with
  ``smoothing_fwhm_bins=3.0``, ``smooth_across_views=True``.
- **Fast + full residual**: Fu & Qi residual :math:`A_\mathrm{acc}(x) -
  A_\mathrm{fast}(x)` using ``SimindComponent(..., "all_interactions")``
  normalised via ``reference_normaliser(full_model)``, **unsmoothed**.

Both corrected arms use ``1/40`` of the expectation history budget,
``damping=0.5`` from zero and the ``1e-5`` positivity floor. Requires SIMIND,
SIRF, NumPy, Matplotlib and ``phantomgen``; allow about 73 minutes after the
:ref:`shared setup <shared-nema>` expectation is cached. See :doc:`/reconstruction`
for the residual model and diagnostics.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.mc_scatter.plot_13_residual_correction

Source: :download:`plot_13_residual_correction.py </examples/mc_scatter/plot_13_residual_correction.py>`.

.. figure:: /_static/examples/residual_correction/reconstructions.png
   :alt: Truth, fast-only, scatter-corrected and residual-corrected slices
   :width: 100%

   Figure 1. Truth, fast-only OSEM, scatter correction and full residual
   correction.

.. figure:: /_static/examples/residual_correction/recovery.png
   :alt: Contrast recovery bars for Truth, Fast only, Fast + SIMIND scatter and Fast + full residual
   :width: 100%

   Figure 2. Hot-sphere contrast recovery for Truth and all three OSEM arms;
   error bars show standard error over three Poisson realisations.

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
   * - Fast only
     - 0.33
     - 0.38
     - 0.49
     - 0.54
     - 0.64
   * - Fast + SIMIND scatter
     - 0.36
     - 0.43
     - 0.56
     - 0.61
     - 0.69
   * - Fast + full residual
     - 0.37
     - 0.41
     - 0.54
     - 0.60
     - 0.91

Full residual correction scores slightly higher at 17 mm (0.37 vs 0.36) but
lower than scatter correction at 22, 28 and 37 mm, while background CoV jumps
from 0.69 to 0.91 (driven in part by leaving the residual unsmoothed). Across
all three realisations, ``effective_objective`` worsens (becomes less negative)
after each update (for example, ``-3.95e6 -> -3.73e6 -> -3.67e6`` for seed
12345), showing that this damped 12-subiteration schedule does not improve the
accurate-model fit after the first update.
