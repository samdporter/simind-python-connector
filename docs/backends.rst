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

SIMIND versions and component outputs
--------------------------------------

The Python, STIR and SIRF interfaces accept ``simind_version``. Set it to
the installed major version and pair the binary with its own ``smc_dir``.
See :ref:`simind-version-compatibility` for centring and execution limitations.

SCATTWIN defaults to ``CA=0`` and returns total output only. To request
components through either adaptor, set the switch before running.

.. code-block:: python

   adaptor.add_runtime_switch("CA", 2)
   outputs = adaptor.run()
   primary = adaptor.get_primary_output()
   scatter = adaptor.get_scatter_output()

For order-0 windows, the connector derives a missing primary or scatter
component when the required native component is available. Native CA outputs
vary by SIMIND version. Getters raise ``KeyError`` when the requested output
is unavailable. See :doc:`usage` for CA settings and MPI configuration.

MPI uses a separate matching ``simind_mpi`` executable and ``mpirun``. With
``set_mpi(processes, split_projections=True)``, the number of views must be
divisible by the process count. PENETRATE is not supported in this mode.
Without splitting, a fixed ``RR`` is rejected for multiple processes because
it can duplicate histories. Use ``set_mpi(None)`` for serial execution.

Reconstructing with STIR or SIRF SPECTUB
----------------------------------------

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
