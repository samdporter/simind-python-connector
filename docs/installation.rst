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

The licensed SIMIND executable and ``smc_dir`` are not included in this
package, installed by ``pip``, or installed by the Docker images. The package
does include a sample ``input.smc`` configuration and reference data. Obtain
the licensed program and manual from the `official
SIMIND downloads page <https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads>`_
and follow its instructions to install it yourself. This connector is
independent of Lund University. Use the executable and ``smc_dir`` from the
same SIMIND build.

.. _simind-version-compatibility:

SIMIND version compatibility
----------------------------

SIMIND V8 is the default supported version. SIMIND V9 support is experimental.
Both versions can be used through the Python, STIR and SIRF interfaces.

Users should select the ``simind_version`` corresponding to their installed
executable. The connector applies version-specific voxel centring corrections
and preserves user-selected SIMIND runtime switches.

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
Use ``CA=2`` to request native primary output. See :doc:`usage` for details.

Some SIMIND V9 builds have aborted or produced incorrect projections, including
SCATTWIN output. Before quantitative use, validate the installed executable and
execution mode with an extended source; MPI users should validate the matching
MPI binary too. See :doc:`simind_validation` for the checks and their scope.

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
- ``SIMIND_VERSION``: ``8`` (default) or ``9``. An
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
