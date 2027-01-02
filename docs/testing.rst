.. _testing:

Testing
=======

Pytest markers identify optional dependencies and slower test groups. Tests with
missing optional dependencies are skipped by ``tests/conftest.py``.

Run tests
---------

.. code-block:: bash

    python -m pytest tests/                 # all available tests
    python -m pytest -m unit                # fast, dependency-free tests
    python -m pytest -m requires_sirf       # tests requiring SIRF
    python -m pytest --cov=simind_python_connector --cov-report=html

CI excludes integration, optional-backend, validation, and ``ci_skip`` tests.
The exact selection is configured in ``pyproject.toml`` and the GitHub Actions
workflow.

Markers
-------

``unit`` marks pure Python tests; ``integration`` and ``slow`` mark longer
checks; ``ci_skip`` marks tests excluded from CI. The ``requires_*`` markers
cover SIRF, STIR, SIMIND, PyTomography, CIL, and phantomgen. ``validation``
marks feature checks against measured SIMIND results, and ``scattwin_data``
marks checks that need SCATTWIN projection data.

Dependency detection imports the Python packages for SIRF, STIR, PyTomography,
and phantomgen, and checks for ``simind`` on ``PATH``. STIR detection prefers
``stir.extra`` and falls back to ``stirextra`` only if ``stir.extra`` is absent.

Container checks
----------------

.. code-block:: bash

    bash scripts/run_container_validation.sh
    bash scripts/run_container_examples.sh
    bash scripts/run_container_validation.sh --only-core
    bash scripts/run_container_validation.sh --only-pytomography
    bash scripts/run_container_examples.sh --only-osem

Both runners skip SIMIND-dependent checks when ``./simind/simind`` is absent.
Use ``--require-simind`` to fail if it is missing. Use
``--docker-platform linux/amd64`` to select a platform explicitly.
``tests/test_container_library_isolation.py`` checks that each image imports
only its target backend.

Measured geometry
-----------------

``tests/test_measured_geometry_simind.py`` compares SIMIND and SIRF SPECTUB in
clockwise, counter-clockwise, non-circular, and anisotropic template geometries.
It uses a small smoke profile by default. Set ``SIMIND_A3_FULL_VALIDATION=1``
for the larger 64³-voxel, 60-view profile.

.. code-block:: bash

    export PATH="$PWD/simind:$PATH"
    export SMC_DIR="$PWD/simind/smc_dir/"
    python -m pytest tests/test_measured_geometry_simind.py -s
    SIMIND_A3_FULL_VALIDATION=1 python -m pytest tests/test_measured_geometry_simind.py -s

Feature validation
------------------

Before quantitative use, validate the installed SIMIND executable with the
extended-source spatial check. It compares spatial distributions from two
independent serial runs; it does not establish quantitative accuracy. Set
``SIMIND_MPI_BIN`` to a matching MPI binary to include the split-projection
comparison.

.. code-block:: bash

    export SIMIND_BIN="/path/to/simind"
    export SMC_DIR="/path/to/smc_dir/"
    export SIMIND_VERSION=8  # set 9 for V9
    export PATH="$(dirname "$SIMIND_BIN"):$PATH"
    unset SIMIND_MPI_BIN
    python -m pytest tests/validation/test_extended_source.py -v

    # Optional MPI comparison
    export SIMIND_MPI_BIN="/path/to/matching/simind_mpi"
    python -m pytest tests/validation/test_extended_source.py -v

Each module in ``tests/validation`` runs a small simulation, checks a stated
tolerance, and appends its result to ``output/validation/<engine>.jsonl``.
Release validation uses SIMIND v8 on Linux/amd64; the runner rejects v9.
Validation runs can take hours. Regenerate the published results with:

.. code-block:: bash

    bash scripts/run_validation.sh --engine v8
    python scripts/validation_report.py --write docs/simind_validation.md

Add tests
---------

Mark new tests for the narrowest applicable dependency group:

.. code-block:: python

    import pytest

    @pytest.mark.unit
    def test_pure_python_logic():
        ...

    @pytest.mark.requires_sirf
    def test_sirf_functionality():
        from sirf.STIR import ImageData
        ...
