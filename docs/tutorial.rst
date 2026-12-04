.. _tutorial:

SIMIND Workflow Tutorial
========================

Progress from a standalone SIMIND simulation to known-activity phantoms,
backend reconstruction, and Monte Carlo scatter correction.

Before starting, install the package (with ``[examples]`` for plotting) and
configure your SIMIND v8 environment as described in :doc:`installation`. Each
example page includes a downloadable Python script you can run from any working
directory (outputs default to ``output/`` or ``$SIMIND_EXAMPLES_OUTPUT``).

1. Basic Simulation
-------------------

Run a minimal voxel-phantom simulation and inspect the returned Interfile
projections:

- **Run:** :doc:`example_pages/basic_simulation` (single window, 4 views,
  ``NN=8``) and :doc:`example_pages/multi_window` (multiple energy windows).
- **Learn:** configuring ``SimindPythonConnector``, setting energy windows,
  passing runtime switches (``FI``, ``CC``, ``NN``, ``RR``), and reading
  ``ProjectionResult`` arrays.
- **Guide:** :doc:`usage`.

2. Phantoms, Configuration, and Normalisation
---------------------------------------------

Move from toy arrays to analytic/library phantoms, custom scanner configs,
and quantitative scaling:

- **Run:** :doc:`example_pages/phantom_library` (install ``phantomgen`` for the
  NEMA/IEC phantom), :doc:`example_pages/custom_configuration`,
  :doc:`example_pages/density_conversion`, and
  :doc:`example_pages/scattwin_vs_penetrate`.
- **Learn:** building ``AnalyticPhantom``, ``LibraryPhantom``, and
  ``VoxelPhantom`` objects; converting attenuation/HU maps to SIMIND densities;
  and distinguishing history budgets (``quantization_scale``, ``NN``) from
  count scaling (``set_activity`` / Index 25 or reference normalisation).
- **Guides:** :doc:`phantoms`, :doc:`normalisation`, and
  :doc:`simind_validation`.

3. Reconstruction Backends and DICOM Geometry
---------------------------------------------

Pass SIMIND projections directly into your reconstruction framework or match a
measured DICOM acquisition:

- **Run:** :doc:`example_pages/stir_osem`, :doc:`example_pages/sirf_osem`,
  :doc:`example_pages/pytomography_osem`, and :doc:`example_pages/dicom_recipe`.
- **Learn:** using ``StirSimindAdaptor``, ``SirfSimindAdaptor``, and
  ``PyTomographySimindAdaptor``; handling axis and start-angle differences; and
  aligning simulated geometry with a DICOM template.
- **Guides:** :doc:`backends`, :doc:`geometry`, and :doc:`usage`.

4. Monte Carlo Scatter Correction and CIL
-----------------------------------------

Use SIMIND inside iterative reconstruction as a periodic additive scatter or
residual estimator (requires SIRF and ``phantomgen``, plus CIL for the CIL
examples):

- **Run:** :doc:`example_pages/mc_scatter_osem`,
  :doc:`example_pages/scatter_normalisation`,
  :doc:`example_pages/residual_correction`, :doc:`example_pages/cil_scatter`,
  and :doc:`example_pages/cil_rdp_svrg`.
- **Learn:** damped additive updates, reference/measured scatter scaling, and
  refreshing stochastic gradients in SVRG/SAGA.
- **Guides:** :doc:`reconstruction` and :doc:`example_pages/index` (includes
  notes on the shared cached NEMA simulation).

Real Y-90 Data (Optional)
-------------------------

The Y-90 CT conversion and effective attenuation energy pages
(:doc:`example_pages/y90_ct_conversion`,
:doc:`example_pages/y90_effective_energy`) use local measured data pointed to by
``SIMIND_CONNECTOR_Y90_DATA``; see :doc:`datasets`.
