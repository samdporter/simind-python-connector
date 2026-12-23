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

This project is independent of and not affiliated with Lund University or the
SIMIND project. Download and license SIMIND separately from the official site:

- `SIMIND Monte Carlo Program <https://www.msf.lu.se/en/research/simind-monte-carlo-program>`_
- `SIMIND Manual <https://www.msf.lu.se/en/research/simind-monte-carlo-program/manual>`_

Runtime Environment and v8/v9 Setup
-----------------------------------

Pair the SIMIND executable with the ``smc_dir`` data directory from the same
release:

- ``SIMIND_BIN``: path to the serial ``simind`` executable (otherwise the
  connector searches for ``simind`` on ``PATH``).
- ``SIMIND_MPI_BIN``: optional path to ``simind_mpi`` for MPI runs; when unset,
  the executor looks for ``simind_mpi`` next to ``SIMIND_BIN`` (when it is a
  path) or on ``PATH``.
- ``SMC_DIR``: path to that release's ``smc_dir`` data directory. SIMIND
  requires a **trailing slash** on ``SMC_DIR``.
- ``SIMIND_VERSION``: ``8`` (default, supported) or ``9`` (experimental). An
  explicit ``simind_version`` argument on a connector or adaptor overrides this
  variable.

.. code-block:: bash

    export SIMIND_BIN="/path/to/simind-v8/simind"
    export SIMIND_MPI_BIN="/path/to/simind-v8/simind_mpi"  # optional
    export SMC_DIR="/path/to/simind-v8/smc_dir/"
    export SIMIND_VERSION=8

``SIMIND_VERSION`` controls voxel-map origin centring, so using the wrong
version displaces the source and density maps.

.. list-table::
   :header-rows: 1

   * - SIMIND
     - Support
     - What to use
   * - v8
     - Supported (default)
     - Use v8 for production runs.
   * - v9
     - Experimental
     - Use the default voxel orientation (``DI=0``, Index 32 = 0, no ``OR`` override).

.. warning::

   On Linux, the v9.0 Intel build can abort or silently corrupt SCATTWIN
   projections. See :doc:`simind_validation`.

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
