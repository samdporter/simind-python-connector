Reconstruct with SIMIND corrections
===================================

Use SIMIND projections to estimate an additive correction for iterative SPECT
reconstruction. The SIRF OSEM and CIL workflows below use
``SirfSimindAdaptor`` and SIRF ``ImageData`` and ``AcquisitionData`` objects.
For CIL, also install ``cil``. See :doc:`backends` for dependencies.

- Use ``ScatterCorrection`` for scatter estimates in :ref:`recon-sirf-osem`
  or :ref:`recon-cil`.
- Use :ref:`recon-residual` to account for the difference between a fast
  acquisition model and a more accurate one.

Forward Model
-------------

For measured projections :math:`y`, the Poisson mean at update :math:`k` is

.. math::

    \mu(x) = A x + \eta_k, \qquad \eta_k = \max(D_k, \varepsilon), \qquad
    D_k = (1 - \alpha) D_{k-1} + \alpha\,\mathrm{estimate}(x_k),

where :math:`A` is the fast SIRF linear acquisition model (e.g. SPECTUB with
attenuation), ``estimate`` is a :class:`~simind_python_connector.recon.CorrectionModel`
evaluated at image :math:`x_k`, :math:`\alpha \in (0, 1]` is ``damping``, and
:math:`\varepsilon > 0` is ``floor``. Only :math:`\eta_k` is floored so that
damped updates combine linearly in :math:`D_k`.

Key behaviours:

- **Linearity preserved**: The correction enters the data fidelity
  :math:`\mathrm{KL}(y;\; A x + \eta_k)`, keeping :math:`A` linear so CIL
  algorithms, operator norms, and preconditioners remain valid.
- **Non-zero damping start**: With ``damping < 1``, starting from zero biases
  early updates low (e.g. ``damping=0.5`` yields only 50% after one update).
  Initialise with ``initial_additive`` or (for CIL) ``CorrectionCallback.prime(initial)``.
- **Scoring routines**: With PENETRATE, :class:`~simind_python_connector.recon.ScatterCorrection`
  uses ``all_interactions - geom_coll_primary`` (phantom scatter, septal
  penetration, collimator scatter, and X-rays). With SCATTWIN, it uses
  ``sca_wN`` (phantom scatter only). Prefer PENETRATE for high-energy isotopes.
- **Normalisation**: Because SIMIND scales source maps to a fixed photon-history
  budget rather than image magnitude, every :class:`~simind_python_connector.recon.SimindProjector`
  requires either ``normalise=...`` (e.g. ``reference_normaliser(full_model)``
  against :math:`A x`, or ``measured_normaliser(measured)`` against measured
  counts) or ``activity_mbq=...`` (a callable returning total MBq from ``x``,
  e.g. ``lambda x: float(x.as_array().sum())`` when ``x`` is in MBq, paired with
  ``time_per_projection_s``). See :doc:`normalisation`.

.. _recon-sirf-osem:

Run SIRF OSEM
-------------

.. code-block:: python

    from simind_python_connector.recon import (
        AdditiveUpdater, ScatterCorrection, SimindProjector, UpdateSchedule,
        reference_normaliser,
    )
    from simind_python_connector.recon.osem import run_osem_with_corrections

    projector = SimindProjector(
        adaptor, template, mu_map,
        normalise=reference_normaliser(full_model), seed=1,
    )
    correction = ScatterCorrection(
        projector, smoothing_fwhm_bins=3.0, smooth_across_views=True,
    )
    zero_additive = measured.get_uniform_copy(0)  # Start with no scatter estimate.
    updater = AdditiveUpdater(
        correction, UpdateSchedule(every=10), zero_additive, damping=0.5,
    )
    image = run_osem_with_corrections(
        measured, make_model, initial, updater,
        num_subsets=5, subiterations_per_update=10, num_updates=3,
    )

- ``template`` supplies the projection geometry for ``SimindProjector`` (either
  ``measured`` or a clean template ``AcquisitionData``).
- ``full_model`` is the full-data linear model (with no additive term), kept
  separate for ``reference_normaliser``. To scale scatter pixel-wise to
  measured data instead, pass ``ScatterCorrection(projector, measured=measured, ...)``
  with ``measured_normaliser(measured)`` (see :ref:`scaling-scatter-to-measured-data`
  and :doc:`example_pages/scatter_normalisation`).
- The first OSEM pass uses ``initial_additive`` with the floor applied.
  If you already have a scatter estimate, pass it as ``initial_additive``
  when constructing ``AdditiveUpdater``.
- ``make_model`` must return a fresh, configured, not-yet-set-up SIRF
  acquisition model on every call (with a fresh matrix if matrix-based).
- ``run_osem_with_corrections`` ignores ``updater.schedule``: it runs
  ``num_updates + 1`` passes of ``subiterations_per_update`` subiterations
  (which must be a multiple of ``num_subsets``) and calls ``updater.update_now``
  between passes.

.. _recon-cil:

Run CIL with scheduled corrections
----------------------------------

.. code-block:: python

    from cil.optimisation.algorithms import ISTA
    from cil.optimisation.functions import IndicatorBox, SumFunction
    from simind_python_connector.recon.cil import (
        CorrectionCallback, build_subset_objectives,
    )

    objectives = build_subset_objectives(
        measured, zero_additive, make_model,
        num_subsets=5, initial_image=initial,
    )
    callback = CorrectionCallback(updater, objectives)
    callback.prime(initial)  # CIL-only: populate initial estimate before run()
    algorithm = ISTA(
        initial=initial, f=SumFunction(*objectives.functions),
        g=IndicatorBox(lower=0), step_size=step,
    )
    algorithm.run(100, callbacks=[callback])

- ``objectives.functions`` work inside ``SumFunction``, ``SVRGFunction``, or
  ``SAGAFunction``; after each scheduled refresh, ``CorrectionCallback`` calls
  ``refresh_stochastic_state`` to recompute stored gradients, then invokes
  ``on_update(algorithm, updater)`` if supplied.
- ``UpdateSchedule(every, first=None, stop_at=None)`` counts CIL iterations
  (subiterations for subset algorithms). ``first=0`` updates in the initial
  callback (after iteration-0 objective evaluation). ``stop_at`` is exclusive:
  ``run(48)`` with ``every=12, stop_at=48`` updates at iterations 12, 24, and
  36; a refresh at iteration :math:`k` takes effect from iteration :math:`k + 1`
  (a refresh in the final callback has no effect on the returned image).
- Update every 1–2 epochs early on when the image changes rapidly, and set
  ``stop_at`` to freeze the additive term for final iterations.

See :doc:`example_pages/mc_scatter_osem`, :doc:`example_pages/cil_scatter`, and
:doc:`example_pages/cil_rdp_svrg` for complete workflows.

.. _recon-residual:

Apply residual correction (Fu & Qi)
-----------------------------------

Fu & Qi (Med Phys 37:704, 2010) reconstruct with a fast model while matching
the forward projection of an accurate model via the residual additive term:

.. math::

    x^{(n+1)} = \arg\max_{x \ge 0} \Psi_\mathrm{fast}\big(x \mid y,\;
    r + (A_\mathrm{acc} - A_\mathrm{fast})\, x^{(n)}\big)

.. code-block:: python

    from simind_python_connector.recon import (
        AdditiveUpdater, ResidualCorrection, SimindComponent,
        SimindProjector, UpdateSchedule, reference_normaliser,
    )

    projector = SimindProjector(
        adaptor, template, mu_map,
        normalise=reference_normaliser(fast_model, "geom_coll_primary"),
        seed=1,
    )
    accurate = SimindComponent(projector, "all_interactions")
    correction = ResidualCorrection(
        accurate, fast_model, base_additive=zero_additive,
    )
    updater = AdditiveUpdater(
        correction, UpdateSchedule(every=10), zero_additive, damping=1.0,
    )

``fast_model`` must be a full-data linear model with no additive term (separate
from the model instances returned by ``make_model``). For a SIRF accurate
model, pass ``accurate_model.direct``.

.. list-table:: Residual correction recipes
   :header-rows: 1

   * - Recipe
     - Accurate model
     - SIMIND settings
     - ``base_additive``
     - Corrects
   * - Geometric residual
     - ``SimindComponent(projector, "geom_coll_primary")``
     - PENETRATE, Index 53 = 0, Index 19 = 2
     - scatter estimate (fixed or from ``ScatterCorrection``)
     - collimator & detector response only
   * - Full residual
     - ``SimindComponent(projector, "all_interactions")``
     - PENETRATE, Index 53 = 1, Index 19 = 3
     - background only (usually ``zero_additive``)
     - resolution, scatter, penetration & collimator scatter
   * - PSF residual (no SIMIND)
     - ``psf_model.direct``
     - none
     - scatter estimate
     - resolution modelling at fast-model cost

Because scattering, penetration, and flooring negative residuals violate the
monotonicity assumptions of Fu & Qi's convergence theorem, monitor convergence
empirically using ``effective_objective(measured, correction)`` (available for
``ResidualCorrection`` only, returning the accurate model's Poisson NLL
evaluated at ``last_accurate + base_additive``) via
``CorrectionCallback(..., on_update=lambda alg, upd: ...)``. A rising trend
beyond Monte Carlo noise indicates the update interval or damping needs
adjustment. See :doc:`example_pages/residual_correction`.

Notes and Troubleshooting
-------------------------

**CIL acquisition storage**: In SIRF 3.10.1 / STIR 6.4, native acquisition
subsetting crashes on file-backed data, and changing the storage scheme does
not convert existing objects. ``build_subset_objectives`` and
``set_subset_additive`` therefore set process-wide memory storage before
cloning their inputs. For manual subsetting outside these helpers, select
memory storage before creating or loading data:

.. code-block:: python

    import sirf.STIR as sirf

    sirf.AcquisitionData.set_storage_scheme("memory")

Do not mutate the storage scheme concurrently with driver calls.

**SPECTUB cache interference**: Separately configured SPECTUB matrices can
share cached views and corrupt residual corrections. Disable all-views caching
on every participating matrix; see :doc:`spectub_cache_interference`.
