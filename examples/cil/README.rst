Core Imaging Library (CIL)
--------------------------

Regularised reconstructions using CIL with SIMIND projection operators.

- ``plot_14_cil_scatter.py``: CIL ISTA with refreshed SIMIND scatter estimates.
- ``plot_15_cil_rdp_svrg.py``: SIRF relative difference prior (RDP) with CIL SVRG, compared with OSEM.

Prerequisites
-------------

Requires SIMIND, SIRF, CIL and ``phantomgen``. Install CIL using its own
instructions, then install the examples extra:

.. code-block:: bash

   pip install "simind-python-connector[examples]"
