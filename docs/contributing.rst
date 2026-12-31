.. _contributing:

Contributing
============

Install the development dependencies, run the relevant tests and checks, then
open a pull request.

Setup and checks
----------------

.. code-block:: bash

    pip install -e ".[dev]"
    python -m pytest tests/
    ruff check .
    ruff format --check .
    sphinx-build -b html -W --keep-going docs docs/_build/html

Release process
---------------

Keep release notes in ``CHANGELOG.md`` under ``## [Unreleased]`` and in the
matching ``Unreleased`` section of ``docs/changelog.rst``. Before a release,
move those notes into matching dated sections in both files. Check the supported
SIMIND versions and validation statements, and run the unit and applicable
integration tests, Ruff checks, and warning-free documentation build.

Validate release metadata without changing files:

.. code-block:: bash

    python scripts/prepare_release.py X.Y.Z --date YYYY-MM-DD --check

After the dated notes are ready, prepare metadata with:

.. code-block:: bash

    bash scripts/release.sh X.Y.Z

The script updates the eight version surfaces: ``pyproject.toml``, ``uv.lock``,
``CHANGELOG.md``, ``docs/changelog.rst``, ``CITATION.cff``, ``.zenodo.json``,
``simind_python_connector/__init__.py``, and ``docs/conf.py``. It does not
commit, tag, push, or publish.

Review the complete diff and working tree. Implementation or test corrections are committed
separately, before the release metadata. Check that nothing else is staged,
stage only the eight version surfaces, review them, then commit:

.. code-block:: bash

    git status
    git diff --cached
    git add pyproject.toml uv.lock CHANGELOG.md docs/changelog.rst \
        CITATION.cff .zenodo.json simind_python_connector/__init__.py docs/conf.py
    git diff --cached --stat
    git diff --cached
    git commit -m "chore: release X.Y.Z"

Tag and push the release commit, and publish the GitHub release from that tag.
Publishing starts the workflow that builds the tagged docs, runs tests, checks
the version, and uploads the package to PyPI. Pushing a tag alone does not
publish to PyPI.
