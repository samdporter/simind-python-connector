Core Imaging Library (CIL)
--------------------------

Regularised reconstructions using CIL with SIMIND projection operators.

- ``plot_14_cil_scatter.py``: CIL ISTA with refreshed SIMIND scatter estimates.
- ``plot_15_cil_rdp_svrg.py``: SIRF relative difference prior (RDP) with CIL SVRG, compared with OSEM.
- ``plot_16_spectral_unmixing.py``: Joint Tc-99m/I-123 spectral reconstruction with SIRF and CIL; see ``../../docs/example_pages/spectral_unmixing.rst``.

Prerequisites
-------------

Requires SIMIND, SIRF, CIL and ``phantomgen``. Install SIRF and CIL separately
as described in the installation guide, then install the examples extra. The
connector has no ``[cil]`` extra. The spectral unmixing example uses SIMIND v8.

.. code-block:: bash

   pip install "simind-python-connector[examples]"

Run the spectral smoke case from the repository root:

.. code-block:: bash

   python -m examples.cil.plot_16_spectral_unmixing --smoke
