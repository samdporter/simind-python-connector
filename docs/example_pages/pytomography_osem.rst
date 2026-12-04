PyTomography adaptor OSEM
=========================

Simulate a ``32 x 32 x 32`` hot-sphere phantom (``4.0 mm`` voxels) with
``PyTomographySimindAdaptor`` and reconstruct with PyTomography OSEM, without
and with SIMIND's scatter estimate as an additive term. Requires SIMIND,
PyTomography, PyTorch, NumPy, and Matplotlib.

Download the script: :download:`plot_07c_pytomography_adaptor_osem.py
</examples/backends/plot_07c_pytomography_adaptor_osem.py>`.

PyTomography details
--------------------

``PyTomographySimindAdaptor`` takes ``(x, y, z)`` ``torch.Tensor`` volumes
with ``voxel_size_mm=4.0`` directly—no Interfile image builder is needed—and
returns ``(view, radial, axial)`` ``torch.Tensor`` outputs. ``object_meta`` and
``proj_meta`` are read via ``pytomography.io.SPECT.simind.get_metadata`` from
``adaptor.get_output_header_path("tot_w1")`` (SIMIND's ``.h00`` header, not a
converted ``.hs`` header; see :doc:`/geometry`).

``SPECTAttenuationTransform`` takes the ``(x, y, z)`` ``mu_tensor`` directly
with no x-flip. ``algorithms.OSEM`` runs 2 iterations × 4 subsets with no PSF
transform, passing ``scatter_tensor.clamp(min=1e-5)`` as ``additive_term`` to
``likelihoods.PoissonLogLikelihood``.

.. figure:: /_static/examples/pytomography_osem/pytomography_osem.png
   :alt: Source, projection, two PyTomography OSEM reconstructions and a profile
   :width: 100%

   Figure 1. Input source, view 0 projection, PyTomography OSEM reconstructions
   (transposed from ``(x, y, z)`` for display, independently auto-scaled
   without colorbars), and hot-sphere profiles normalised to each image's
   background mean.

Without a PSF transform both reconstructions remain blurred; including the
SIMIND scatter estimate slightly reduces the normalised background level.
