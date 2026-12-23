.. _installation:

Installation
============

Requirements:

- Python 3.10+
- A separate SIMIND installation to execute simulations (not bundled or
  installed by ``pip``)
- Optional, depending on your workflow: STIR Python, SIRF, PyTomography, CIL, or
  ``phantomgen``

Install the Python Package
--------------------------

Install from PyPI:

.. code-block:: bash

    pip install simind-python-connector

Include ``[examples]`` for plotting dependencies (``matplotlib``, ``pooch``), or
``[recon]`` for ``scipy``:

.. code-block:: bash

    pip install "simind-python-connector[examples]"

The NEMA/IEC phantom examples also require ``phantomgen``:

.. code-block:: bash

    pip install "phantomgen @ git+https://github.com/varzakis/phantomgen"

For local development from a git checkout:

.. code-block:: bash

    git clone https://github.com/samdporter/simind-python-connector.git
    cd simind-python-connector
    pip install -e ".[dev,examples]"

SIMIND Installation
-------------------

This connector is independent of Lund University. SIMIND is licensed separately.
Download the `SIMIND executable and manual <https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads>`_
from Lund University. Use the executable and ``smc_dir`` from the same build.

- ``SIMIND_BIN``: path to the serial ``simind`` executable (otherwise the
  connector searches for ``simind`` on ``PATH``).
- ``SIMIND_MPI_BIN``: optional path to ``simind_mpi`` for MPI runs; when unset,
  the executor looks for ``simind_mpi`` next to ``SIMIND_BIN`` (when it is a
  path) or on ``PATH``.
- ``SMC_DIR``: path to that release's ``smc_dir`` data directory. SIMIND
  requires a **trailing slash** on ``SMC_DIR``.
- ``SIMIND_VERSION``: ``8`` (default) or ``9``. An
  explicit ``simind_version`` argument on a connector or adaptor overrides this
  variable.

For a new Linux installation using the tested v9.0 Intel build:

.. code-block:: bash

    export SIMIND_BIN="/path/to/simind-v9/simind"
    export SIMIND_MPI_BIN="/path/to/simind-v9/simind_mpi"  # optional
    export SMC_DIR="/path/to/simind-v9/smc_dir/"
    export SIMIND_VERSION=9

The connector defaults to v8 for compatibility with existing installations.
For v8, change all paths above to your v8 installation and set
``SIMIND_VERSION=8``. This setting controls :doc:`voxel centring <geometry>`.
It does not select or detect the executable.

.. warning::

   For Linux SCATTWIN, use the v9.0 Intel build dated 23 December 2026 or
   fall back to v8. Earlier v9 builds could crash or silently corrupt
   projections. Check the compile date near the end of the ``.res`` file.
   See :doc:`simind_validation` for the tests we ran.

Repo/Docker Layout
------------------

For the repository helper scripts and Docker builds, place SIMIND under
``./simind/simind`` and ``./simind/smc_dir/`` and ensure the binary is
executable:

.. code-block:: bash

    chmod +x ./simind/simind

Quick Verification
------------------

.. code-block:: bash

    python -c "import simind_python_connector as s; print(s.__version__)"
    command -v "${SIMIND_BIN:-simind}" && echo "SIMIND found" || echo "SIMIND missing"
