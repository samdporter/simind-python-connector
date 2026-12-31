RDP regularisation with SVRG
============================

Compare scatter-corrected SIRF OSEM against a CIL ``SVRGFunction``
reconstruction using a SIRF ``RelativeDifferencePrior`` (RDP). Both arms
update SIMIND scatter from the current image using
``reference_normaliser(full_model)``, ``smoothing_fwhm_bins=3.0``,
``smooth_across_views=True``, ``damping=0.5`` and ``1/40`` of the expectation
history budget. Requires SIMIND, SIRF, CIL, NumPy, Matplotlib and
``phantomgen``; allow about 3.3 hours after the :ref:`shared setup <shared-nema>`
expectation is cached.

Run from the :ref:`repository root <example-checkout>` so Python can find
the shared helpers.

.. code-block:: bash

   python -m examples.cil.plot_15_cil_rdp_svrg

Source: :download:`plot_15_cil_rdp_svrg.py </examples/cil/plot_15_cil_rdp_svrg.py>`.

How SVRG handles scatter updates
--------------------------------

``SVRGFunction`` wraps six subset objectives (``Sampler.sequential(6)``,
``snapshot_update_interval=12``), each carrying ``beta / 6`` of the prior
strength (``beta=0.20``) so the subset gradients sum to the full prior. Whenever
``UpdateSchedule(every=18, stop_at=144)`` triggers a scatter refresh (every 3
epochs / 18 subiterations), ``CorrectionCallback`` updates the subset KL
objectives and calls ``refresh_stochastic_state`` to recompute SVRG's stored
snapshot gradient against the new additive term (see :doc:`/reconstruction`).

The RDP+SVRG run uses 24 epochs (144 subiterations) with
``AdaptiveSensitivity`` preconditioning and ``step_size=0.1``; ``step_size=0.5``
caused edge voxels to grow without bound under the combined RDP and refreshed
scatter. The OSEM reference runs 6 subsets for 8 full iterations (4 passes × 12
subiterations).

.. figure:: /_static/examples/cil_rdp_svrg/reconstructions.png
   :alt: Truth, OSEM and RDP-SVRG reconstruction slices
   :width: 100%

   Figure 1. Truth, OSEM and RDP+SVRG reconstructions.

.. figure:: /_static/examples/cil_rdp_svrg/recovery.png
   :alt: Contrast recovery bars for Truth, OSEM and RDP + SVRG
   :width: 100%

   Figure 2. Hot-sphere contrast recovery for Truth, OSEM and RDP+SVRG; error
   bars show standard error over three Poisson realisations.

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
   * - OSEM
     - 0.36
     - 0.43
     - 0.56
     - 0.61
     - 0.69
   * - RDP + SVRG
     - 0.24
     - 0.29
     - 0.42
     - 0.50
     - 0.35

At ``beta=0.20`` and ``step_size=0.1``, RDP+SVRG halves background CoV (0.69 to
0.35) while reducing hot-sphere recovery across all four diameters.
