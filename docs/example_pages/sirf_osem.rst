SIRF adaptor OSEM
=================

Simulate a ``32 x 32 x 32`` hot-sphere phantom (``4.0 mm`` voxels) with
``SirfSimindAdaptor`` and reconstruct with SIRF OSEM, without and with SIMIND's
scatter estimate as an additive term. Requires SIMIND, SIRF (``sirf.STIR``),
NumPy, and Matplotlib.

Download the script: :download:`plot_07b_sirf_adaptor_osem.py
</examples/backends/plot_07b_sirf_adaptor_osem.py>`.

SIRF details
------------

``STIRSPECTImageDataBuilder`` writes Interfile ``.hv`` volumes read as
``sirf.ImageData``, while ``SirfSimindAdaptor`` returns ``sirf.AcquisitionData``
for ``get_total_output(window=1)`` and ``get_scatter_output(window=1)``. Because
SIRF wraps STIR's ``SPECTUB`` matrix
(`UCL/STIR#452 <https://github.com/UCL/STIR/issues/452>`_), ``spectub_attenuation_array(mu_map)``
(an x-flip) is passed to ``sirf.SPECTUBMatrix.set_attenuation_image`` (see
:doc:`/backends`).

``sirf.OSMAPOSLReconstructor`` runs 4 subsets and 8 subiterations with
``set_resolution_model(0.0, 0.0, False)``. The scatter-corrected arm passes
``scatter.maximum(1e-5)`` to ``acq_model.set_additive_term``.

.. figure:: /_static/examples/sirf_osem/sirf_osem.png
   :alt: Source, projection, two SIRF OSEM reconstructions and a profile
   :width: 100%

   Figure 1. Input source, view 0 projection, SIRF OSEM reconstructions
   (independently auto-scaled without colorbars), and hot-sphere profiles
   normalised to each image's background mean.

Both reconstructions remain blurred without a resolution model; adding the
SIMIND scatter estimate slightly lowers the normalised background profile
between the sphere and cylinder edge.
