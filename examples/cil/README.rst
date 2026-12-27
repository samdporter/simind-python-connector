Core Imaging Library (CIL) Examples
---------------------------------

Examples demonstrating regularised iterative reconstruction using the Core Imaging Library (CIL) backend with SIMIND projection operators.

- ``plot_14_cil_scatter.py``: CIL OSEM reconstruction with SIMIND-generated scatter estimation.
- ``plot_15_cil_rdp_svrg.py``: Advanced CIL regularised reconstruction using Robust Prior (RDP) and SVRG.
- ``plot_18_spectral_unmixing.py``: Joint Tc-99m/I-123 spectral reconstruction with SIRF and CIL; see ``../../docs/example_pages/spectral_unmixing.rst``.

Prerequisites
-------------

The CIL examples require CIL and core connectors. The spectral unmixing example also requires SIRF, SIMIND v8 and the ``examples`` plotting extra. Install SIRF and CIL separately as described in the installation guide; the connector has no ``[cil]`` extra:

.. code-block:: bash

   pip install "simind-python-connector[examples]"

Run the spectral smoke case from the repository root:

.. code-block:: bash

   python -m examples.cil.plot_18_spectral_unmixing --smoke
