.. _introduction:

Introduction
============

``simind-python-connector`` wraps SIMIND configuration, subprocess/MPI execution,
and Interfile header conversion in Python. SIMIND is licensed and installed
separately—this project is independent of SIMIND and Lund University (see
:doc:`installation`).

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

Next Steps
----------

- Set up SIMIND v8 and optional extras in :doc:`installation`.
- Learn the Python API and adaptor patterns in :doc:`usage`.
- Check axis and start-angle conventions across packages in :doc:`geometry`.
