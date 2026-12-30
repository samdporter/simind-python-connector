.. _tutorial:

SIMIND Workflow Tutorial
========================

Use this path to go from a first SIMIND run to a calibrated reconstruction
workflow. Script-based examples link to downloads and explain their outputs;
the :doc:`example_pages/index` page lists all examples and inline recipes.

Install the package with ``[examples]`` and configure SIMIND as described in
:doc:`installation`. Gallery scripts write to ``output/`` by default; set
``SIMIND_EXAMPLES_OUTPUT`` to change the location. Run scripts from the
repository root with ``PYTHONPATH=.``; some use shared helpers from
``examples/``.

1. Basic Simulation
-------------------

Start with :doc:`example_pages/basic_simulation`. It writes a small voxel
phantom, runs four views, and returns a ``ProjectionResult`` whose array is
shaped ``(view, axial, bin)``. Then see :doc:`usage` for windows, switches, and
output components.

2. Phantoms, Configuration, and Normalisation
---------------------------------------------

Use :doc:`example_pages/phantom_library` to compare analytic, built-in, and
NEMA/IEC voxel phantoms. The returned projections share the configured scanner
geometry; :doc:`phantoms` explains image axes and units. Source quantisation
controls how finely voxel weights are represented; ``NN`` controls simulated
histories. Activity and reference scaling control output counts; see
:doc:`normalisation`. V9 users should also read :doc:`simind_validation`.

3. Reconstruction Backends and DICOM Geometry
---------------------------------------------

Choose :doc:`example_pages/sirf_osem` for a native SIRF workflow, or
:doc:`example_pages/dicom_recipe` to load DICOM projections without SIMIND.
Adaptors return native backend objects; :doc:`backends` and :doc:`geometry`
explain their array layouts, angles, and template matching.

4. Monte Carlo Scatter Correction and CIL
-----------------------------------------

The :doc:`example_pages/mc_scatter_osem` workflow periodically updates an
additive SIMIND scatter estimate during OSEM. It requires SIRF and
``phantomgen``; CIL is needed for CIL workflows. Read :doc:`reconstruction` for
update schedules, damping, and residual correction.

Real Y-90 Data (Optional)
-------------------------

The Y-90 CT conversion and effective attenuation energy pages
(:doc:`example_pages/y90_ct_conversion`,
:doc:`example_pages/y90_effective_energy`) use local measured data pointed to by
``SIMIND_CONNECTOR_Y90_DATA``; see :doc:`datasets`.
