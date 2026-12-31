Scale projections to counts
===========================

Set the projection count scale before comparing simulated projections with
measured or analytic projections. Use known activity and acquisition time when
you have them, or scale to a reference projection. Source-map quantisation and
the photon multiplier control Monte Carlo noise.

.. contents:: On this page
   :local:
   :depth: 1

Set known activity and acquisition time
---------------------------------------

When the total activity is known, set SIMIND Index 25 (activity [MBq] ×
acquisition time per projection [s]):

.. code-block:: python

    connector.set_activity(activity_mbq=source.sum(), time_per_projection_s=20.0)
    outputs = connector.run()

``source.sum()`` equals total activity only when voxel values are in MBq per
voxel; otherwise pass the known total activity in MBq directly. For a
:class:`~simind_python_connector.phantoms.VoxelPhantom` (whose ``activity_mbq``
is in MBq/voxel), ``configure_phantom(..., time_per_projection_s=1.0)`` and
``set_phantom(..., time_per_projection_s=1.0)`` set Index 25 automatically
(defaulting to ``1.0`` s).

Scale to a reference projection
-------------------------------

When activity is unknown, compute a global scalar factor with
:func:`simind_python_connector.normalisation.scale_to_reference` and apply it
to every output from the same run:

.. list-table::
   :header-rows: 1

   * - Reference available
     - ``component`` (SIMIND)
     - ``reference``
     - ``mask``
   * - Analytic projector (e.g. SIRF/STIR)
     - ``geom_coll_primary`` (PENETRATE)
     - forward projection of the same image
     - optional (e.g. thresholded forward-projected body mask)
   * - Measured data only
     - ``tot_wN`` (SCATTWIN) or ``all_interactions`` (PENETRATE)
     - measured projection
     - optional

With an analytic projector:

.. code-block:: python

    from simind_python_connector.normalisation import scale_to_reference

    factor = scale_to_reference(
        outputs["geom_coll_primary"].projection,
        analytic_projection,
        method="sum",
    )
    scaled = {k: v.projection * factor for k, v in outputs.items()}

Against measured data:

.. code-block:: python

    factor = scale_to_reference(
        outputs["tot_w1"].projection,
        measured_projection,
        method="sum",
        mask=body_mask_projection,
    )
    scaled = {k: v.projection * factor for k, v in outputs.items()}

- ``method="sum"`` computes ``sum(reference) / sum(component)`` over kept bins.
- ``method="trimmed"`` additionally keeps only bins where
  ``component > min_component`` and ``reference > min_reference``, then trims
  ``trim_fraction`` from each tail of ``reference / component`` before summing.
  Because filtering to ``component > 0`` drops reference counts in bins where
  few simulated primaries landed while retaining all reference counts in
  non-zero bins, ``method="trimmed"`` biases low at low photon counts. Use
  ``method="sum"`` for low-history runs (including inside reconstruction loops;
  see :doc:`reconstruction`) and reserve ``method="trimmed"`` for high-history
  runs with outlier bins.

.. note::
   SCATTWIN ``pri`` excludes phantom scatter but still includes septal
   penetration, collimator scatter, and detector effects; it is not identical
   to PENETRATE ``geom_coll_primary``. An uncalibrated analytic projection
   defines a relative scale only and does not establish absolute detector
   sensitivity.

Reduce Monte Carlo noise
------------------------

Voxel values in SIMIND source (``.smi``) and density (``.dmi``) maps are
**signed** 16-bit integers (``int16``); values ≥ 32768 wrap negative and
corrupt the map, so the connector caps both maps at 32767.

When writing the source map, the connector scales the maximum voxel value to
``32767 * quantization_scale`` and rounds to integer weights:

.. code-block:: python

    source_scaled = source / source.max() * (32767 * quantization_scale)
    source_written = np.clip(np.round(source_scaled), 0, 32767)

- ``quantization_scale`` must be in ``(0, 1]``. The default is
  ``DEFAULT_QUANTIZATION_SCALE = 500 / 32767``; passing ``1.0`` uses the full
  signed 16-bit dynamic range.
- A non-zero source map that rounds entirely to zeros raises ``ValueError``. If
  more than 1% of total source activity falls in voxels that round to zero, the
  connector logs a warning advising a larger ``quantization_scale``.
- Increasing ``quantization_scale`` or the runtime switch ``NN`` (an integer
  ``>= 1``, set via ``photon_multiplier`` on adaptors or
  ``add_runtime_switch("NN", ...)``) simulates more photon histories and
  reduces Monte Carlo noise, **without changing the projection count scale**.
- Multiplying a NumPy source array by a constant leaves ``source_written``
  unchanged because the array is normalised by ``source.max()``.

.. _scaling-scatter-to-measured-data:

Scale scatter to measured data
------------------------------

Dewaraja et al. (Med Phys 44(12):6364–6376, 2017) scale the SIMIND scatter
estimate to measured projections :math:`Y` either pixel-wise,

.. math::

    s_i = G\!\left[ Y_i \,
    \frac{G(S^{\mathrm{SIM}})_i}{G(T^{\mathrm{SIM}})_i} \right],

or with a single global factor,

.. math::

    s_i = b \, S^{\mathrm{SIM}}_i, \qquad b = \frac{\sum_i Y_i}{\sum_i Y^{\mathrm{SIM}}_i}.

Here :math:`G` is a Gaussian smoothing filter, :math:`S^{\mathrm{SIM}}` is the
simulated scatter (``all_interactions - geom_coll_primary`` for PENETRATE;
``sca_wN`` for SCATTWIN), and :math:`T^{\mathrm{SIM}}` (or :math:`Y^{\mathrm{SIM}}`)
is the matching simulated total (``all_interactions`` or ``tot_wN``). The
fraction is set to zero where :math:`G(T^{\mathrm{SIM}})_i \le 0`, and signed
scatter values are not clipped.

Pixel-wise scaling is implemented in :class:`~simind_python_connector.recon.ScatterCorrection`
(which requires SIRF ``AcquisitionData`` inputs):

.. code-block:: python

    from simind_python_connector.recon import (
        ScatterCorrection, SimindProjector, measured_normaliser,
    )

    projector = SimindProjector(..., normalise=measured_normaliser(measured))
    correction = ScatterCorrection(
        projector, measured=measured, smoothing_fwhm_bins=3.0, smooth_across_views=True
    )

- ``SimindProjector`` requires a normaliser (or ``activity_mbq``), even though
  any scalar factor cancels in the pixel-wise ratio. For global scaling instead,
  keep ``normalise=measured_normaliser(measured)`` on ``SimindProjector``
  (passing ``component="tot_wN"`` for SCATTWIN) and omit ``measured=...`` on
  ``ScatterCorrection``.
- ``smooth_across_views=True`` wraps circularly along the view axis, so it
  assumes the views span 360°.

See :doc:`example_pages/scatter_normalisation` for a worked comparison of
these normalisation strategies (note that matching total scatter counts alone
does not guarantee spatial accuracy).
