STIR adaptor OSEM
=================

Simulate a ``32 x 32 x 32`` hot-sphere phantom (``4.0 mm`` voxels) with
``StirSimindAdaptor`` and reconstruct with STIR OSEM, without and with SIMIND's
scatter estimate as an additive term. Requires SIMIND, ``stir``, NumPy, and
Matplotlib.

Download the script: :download:`plot_07a_stir_adaptor_osem.py
</examples/backends/plot_07a_stir_adaptor_osem.py>`.

STIR details
------------

The script writes ``(32, 32, 32)`` source and attenuation volumes with
``STIRSPECTImageDataBuilder`` and loads them as
``stir.FloatVoxelsOnCartesianGrid``; ``StirSimindAdaptor`` converts mm spacing
to SIMIND cm internally. Because STIR ``ProjMatrixByBinSPECTUB`` mirrors x
relative to the attenuation image
(`UCL/STIR#452 <https://github.com/UCL/STIR/issues/452>`_), ``spectub_attenuation_array(mu_map)``
(an x-flip) is passed to ``set_attenuation_image_sptr`` (see :doc:`/backends`).

Configure ``ProjMatrixByBinSPECTUB``, ``ProjectorByBinPairUsingProjMatrixByBin``,
and ``PoissonLogLikelihoodWithLinearModelForMeanAndProjData3DFloat`` without
calling ``set_up()`` on the projector or objective—only call
``recon.set_up(reconstruction)``. Calling ``set_up()`` earlier on direct STIR
bindings can collapse the reconstruction.

``stir.OSMAPOSLReconstruction3DFloat`` runs 4 subsets and 8 subiterations with
no resolution model, flooring ``get_scatter_output(window=1)`` at ``1e-5`` for
the scatter-corrected arm.

.. figure:: /_static/examples/stir_osem/stir_osem.png
   :alt: Source, projection, two STIR OSEM reconstructions and a profile
   :width: 100%

   Figure 1. Input source, view 0 projection, STIR OSEM reconstructions
   (independently auto-scaled without colorbars), and hot-sphere profiles
   normalised to each image's background mean.

Both reconstructions remain blurred because no PSF model is enabled; the
normalised profile shows slightly lower background relative to the hot sphere
when the scatter term is included.
