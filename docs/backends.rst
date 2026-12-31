Choose a backend
================

Use ``SimindPythonConnector`` to run SIMIND directly from Python with NumPy
arrays. Use an adaptor when you want native STIR, SIRF, or PyTomography inputs
and outputs. See :doc:`adaptors` for a workflow for each backend.

Requirements
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Component
     - Required dependency
   * - ``SimindPythonConnector``
     - SIMIND executable. See :doc:`installation` for binary setup.
   * - ``StirSimindAdaptor``
     - STIR Python (``stir`` plus ``stir.extra``, with legacy ``stirextra`` as
       a fallback)
   * - ``SirfSimindAdaptor``
     - SIRF (``sirf.STIR``)
   * - ``PyTomographySimindAdaptor``
     - ``torch``; ``pytomography`` is optional (without it, the adaptor builds
       the same projection layout from the core NumPy output)
   * - Iterative corrections
     - SIRF (``sirf.STIR``) for the SIRF OSEM and CIL workflows, ``scipy``
       for scatter smoothing, and ``cil`` for the CIL workflow

The core connector and all three adaptors accept ``simind_version``. Match
it to the installed binary and its ``smc_dir``. Check
:ref:`simind-version-compatibility` before using v9.

Input and output arrays
-----------------------

.. list-table::
   :header-rows: 1

   * - Interface
     - Image axes
     - Projection object and axes
   * - Python
     - ``(z, y, x)``
     - NumPy array in ``ProjectionResult.projection``, ``(view, axial, bin)``
   * - STIR or SIRF
     - ``(z, y, x)``
     - ``ProjData`` or ``AcquisitionData``, typically ``(tof, axial, view, bin)``
   * - PyTomography
     - ``(x, y, z)``
     - PyTorch tensor, ``(view, bin, axial)`` with the axial axis reversed

See :doc:`geometry` for start angles, header selection and DICOM frame order.
For code, see :doc:`adaptors` and :ref:`mpi-execution`.

Orient attenuation maps for SPECTUB
-----------------------------------

STIR's ``SPECTUB`` projector (up to at least STIR 6.4) mirrors ``x`` relative
to the attenuation map (`UCL/STIR#452 <https://github.com/UCL/STIR/issues/452>`_).
Until fixed upstream, pass the ``(z, y, x)`` attenuation array through
``spectub_attenuation_array`` (which flips it along ``x``) before calling
``set_attenuation_image`` (SIRF) or ``set_attenuation_image_sptr`` (STIR):

.. code-block:: python

   from simind_python_connector.recon import spectub_attenuation_array

   mu_spectub = spectub_attenuation_array(mu_arr)

The flip is controlled by ``SPECTUB_MIRRORS_X`` in
``simind_python_connector.recon.projector``. The STIR and SIRF sentinel tests
in ``tests/recon/test_spectub_sentinel.py`` check that the helper aligns
attenuation with the source. If a backend stops mirroring, verify the
orientation in both supported backends before changing the shared constant.

See :doc:`example_pages/stir_osem` and :doc:`example_pages/sirf_osem` for full
examples.

Utilities and Migration
-----------------------

Native STIR/SIRF objects can be inspected and constructed with
``simind_python_connector.utils`` (``get_array``, ``interfile``,
``simind_utils``) and ``simind_python_connector.builders``
(``STIRSPECTImageDataBuilder``, ``STIRSPECTAcquisitionDataBuilder``).

For legacy v1 backend-wrapper helpers removed in v2, see :doc:`changelog`.
