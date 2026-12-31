.. _installation:

Installation
============

Use Python 3.10 or newer. Running simulations requires a separately
licensed and installed SIMIND executable and its data directory.

.. contents:: On this page
   :local:
   :depth: 1

Install the Python package
--------------------------

.. code-block:: bash

    pip install simind-python-connector

Get SIMIND
----------

This connector is independent of Lund University. SIMIND is licensed separately.
Download the `SIMIND executable and manual <https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads>`_
from Lund University. Use the executable and ``smc_dir`` from the same build.

.. _simind-runtime-setup:

Set the runtime paths
---------------------

Pair the SIMIND executable with the ``smc_dir`` data directory from the same
release. See :ref:`simind-version-compatibility` for details on experimental
V9 support.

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

For a new Linux installation using the tested V9.1 beta Intel build:

.. code-block:: bash

    export SIMIND_BIN="/path/to/simind-v9/simind"
    export SIMIND_MPI_BIN="/path/to/simind-v9/simind_mpi"  # optional
    export SMC_DIR="/path/to/simind-v9/smc_dir/"
    export SIMIND_VERSION=9

The connector defaults to v8 for compatibility with existing installations.
For v8, change all paths above to your v8 installation and set
``SIMIND_VERSION=8``. This setting controls :doc:`voxel centring <geometry>`.
It does not select or detect the executable.


Check the installation
----------------------

.. code-block:: bash

    python -c "import simind_python_connector as s; print(s.__version__)"
    command -v "${SIMIND_BIN:-simind}" && echo "SIMIND found" || echo "SIMIND missing"

Continue with :doc:`tutorial` to run a four-view simulation and inspect its
projection array.

Optional dependencies and development
-------------------------------------

The ``[examples]`` extra installs ``matplotlib`` and ``pooch``. The ``[recon]``
extra installs ``scipy``.

.. code-block:: bash

    pip install "simind-python-connector[examples,recon]"

The NEMA/IEC phantom examples also require ``phantomgen``:

.. code-block:: bash

    pip install "phantomgen @ git+https://github.com/varzakis/phantomgen"

.. _examples-checkout:

Run examples from a checkout
----------------------------

For examples that import shared helpers, install from the repository root.

.. code-block:: bash

    git clone https://github.com/samdporter/simind-python-connector.git
    cd simind-python-connector
    pip install -e ".[dev,examples]"

See :doc:`backends` for STIR, SIRF, and PyTomography setup and
:doc:`reconstruction` for CIL workflows.

Use the Docker scripts
----------------------

For the repository helper scripts and Docker builds, place SIMIND under
``./simind/simind`` and ``./simind/smc_dir/`` and ensure the binary is
executable:

.. code-block:: bash

    chmod +x ./simind/simind

.. _simind-version-compatibility:

SIMIND version compatibility
----------------------------

SIMIND V8 is the default supported version. SIMIND V9 support is experimental.
Set ``simind_version`` to match your executable on the connector or any
adaptor. The connector applies version-specific voxel centring corrections
and preserves your runtime switches.

.. list-table:: Version differences
   :header-rows: 1
   :widths: 24 38 38

   * - Setting
     - V8
     - V9
   * - Voxel centring
     - Default geometry
     - Version-specific source and density offsets
   * - Voxel orientation
     - Non-default orientation can misalign connector geometry
     - Connector-managed voxel phantoms require ``DI=0``, Index 32 = 0
       and no ``OR`` override
   * - SCATTWIN ``CA=1``
     - Total, air and scatter
     - Total and air
   * - SCATTWIN ``CA=2``
     - Total, air, primary and scatter
     - Total, air, primary, scatter and ``ai2``

The table describes native outputs from the tested builds. For order-0 windows
the connector can derive a missing component from the available components.
Use ``CA=2`` to request native primary output. See :ref:`component-outputs`.

.. warning::

   Some v9 builds can finish successfully with corrupted projections.

   - The macOS ARM64 v9.1 beta MPI executable dated 22 December 2026
     produced incorrect projection distributions.
   - Earlier Linux Intel builds could abort or exit normally with corrupted
     SCATTWIN projections. The 23 December 2026 build passed the recorded
     smoke checks. See :doc:`simind_validation`.

The connector keeps your selected engine and execution mode. Before
quantitative use, run the :ref:`extended-source spatial check <check-simind>`
with your installed executable. For MPI, also check the matching MPI binary.
