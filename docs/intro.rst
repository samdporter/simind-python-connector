.. _introduction:

Introduction
============

``simind-python-connector`` configures and runs SIMIND from Python, then reads
its Interfile projections. Install SIMIND separately; see :doc:`installation`.

.. important::

   The licensed SIMIND executable and ``smc_dir`` are not bundled, installed
   by ``pip``, or supplied by the Docker images (the package does include a
   sample ``input.smc`` configuration and reference data). Obtain SIMIND from
   the `official SIMIND downloads page
   <https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads>`_,
   install it under its license, then point this connector to that build's
   executable and ``smc_dir``.

Choosing an Entry Point
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 22 22 16 16

   * - Entry point
     - Inputs
     - Outputs
     - Optional deps
     - When to use
   * - ``SimindPythonConnector``
     - NumPy ``(z, y, x)`` arrays or ``phantoms`` objects
     - ``dict[str, ProjectionResult]`` with ``(view, axial, bin)`` arrays
     - None (SIMIND only)
     - Direct NumPy workflows and custom scripts
   * - ``StirSimindAdaptor``
     - STIR images ``(z, y, x)`` or ``set_phantom()``
     - STIR ``ProjData``
     - ``stir`` + ``stir.extra`` (or ``stirextra``)
     - STIR pipelines and template-matched acquisitions
   * - ``SirfSimindAdaptor``
     - SIRF ``ImageData`` ``(z, y, x)`` or ``set_phantom()``
     - SIRF ``AcquisitionData``
     - SIRF (``sirf.STIR``)
     - SIRF reconstructions and ``recon`` workflows
   * - ``PyTomographySimindAdaptor``
     - ``torch.Tensor`` ``(x, y, z)``
     - ``torch.Tensor`` ``(view, bin, axial)`` + headers
     - ``torch`` + ``pytomography``
     - PyTorch / PyTomography system-matrix pipelines
   * - ``simind_python_connector.recon``
     - Image estimate, acquisition, and forward model
     - Scatter/residual terms and OSEM/CIL reconstructions
     - SIRF (``recon.osem``), CIL + SIRF (``recon.cil``), ``scipy``
     - Iterative reconstruction with periodic MC updates

Choose an entry point above, then follow :doc:`installation` and :doc:`usage`.
For axis and start-angle conventions, see :doc:`geometry`.
