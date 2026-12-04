Backend and Adaptor Dependencies
================================

Use ``SimindPythonConnector`` to run SIMIND directly from Python with NumPy
arrays. Use an adaptor when you want native STIR, SIRF, or PyTomography inputs
and outputs.

Dependency Matrix
-----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Component
     - Required dependency
   * - ``SimindPythonConnector``
     - SIMIND executable (``$SIMIND_BIN`` / ``$SIMIND_MPI_BIN``, else
       ``simind`` / ``simind_mpi`` on ``PATH``). No SIRF, STIR, or PyTomography
       required.
   * - ``StirSimindAdaptor``
     - STIR Python (``stir`` plus ``stir.extra``, with legacy ``stirextra`` as
       a fallback)
   * - ``SirfSimindAdaptor``
     - SIRF (``sirf.STIR``)
   * - ``PyTomographySimindAdaptor``
     - ``torch``; ``pytomography`` is optional (without it, the adaptor builds
       the same projection layout from the core NumPy output)
   * - ``simind_python_connector.recon``
     - SIRF (``sirf.STIR``) and ``scipy``; ``cil`` is optional (required only
       for ``recon.cil``)

Input and Output Layouts
------------------------

- **SIMIND / STIR / SIRF** images are ``(z, y, x)``; **PyTomography** object
  tensors are ``(x, y, z)``.
- ``SimindPythonConnector.run`` returns ``dict[str, ProjectionResult]`` with
  ``(view, axial, bin)`` NumPy arrays. STIR and SIRF adaptors return native
  ``ProjData`` and ``AcquisitionData`` objects (typically 4D
  ``(tof, axial, view, bin)``). ``PyTomographySimindAdaptor`` returns
  ``dict[str, torch.Tensor]`` with ``(view, bin, axial)`` tensors (axial
  reversed).

See :doc:`geometry` for start-angle conventions, header selection, and
DICOM-to-PyTomography frame mapping.

Reconstructing with STIR or SIRF SPECTUB
----------------------------------------

STIR's ``SPECTUB`` projector (up to at least STIR 6.4) mirrors ``x`` relative
to the attenuation map (`UCL/STIR#452 <https://github.com/UCL/STIR/issues/452>`_).
Until fixed upstream, flip the attenuation array along ``x`` (the last axis of a
``(z, y, x)`` array) before calling ``set_attenuation_image`` (SIRF) or
``set_attenuation_image_sptr`` (STIR):

.. code-block:: python

   mu_flipped = mu_arr[..., ::-1]

See :doc:`example_pages/stir_osem` and :doc:`example_pages/sirf_osem` for full
examples.

Utilities and Migration
-----------------------

Native STIR/SIRF objects can be inspected and constructed with
``simind_python_connector.utils`` (``get_array``, ``interfile``,
``simind_utils``) and ``simind_python_connector.builders``
(``STIRSPECTImageDataBuilder``, ``STIRSPECTAcquisitionDataBuilder``).

For legacy v1 backend-wrapper helpers removed in v2, see :doc:`changelog`.
