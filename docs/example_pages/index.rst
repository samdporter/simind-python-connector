Examples
========

Install the plotting dependencies with:

.. code-block:: bash

   pip install "simind-python-connector[examples]"

SIMIND examples also need a separate SIMIND installation; see
:doc:`/installation`. Run scripts from the repository root, for example:

.. code-block:: bash

   PYTHONPATH=. python examples/getting_started/plot_01_basic_simulation.py

Scripts write to ``output/`` by default; set ``SIMIND_EXAMPLES_OUTPUT`` to
change the output directory. Download links are provided on each page. Scripts
that import helpers from ``examples/`` and require the checkout are
``plot_11_mc_scatter_osem.py``, ``plot_12_scatter_normalisation.py``,
``plot_13_residual_correction.py``, ``plot_14_cil_scatter.py``,
``plot_15_cil_rdp_svrg.py`` and ``plot_17_y90_effective_energy.py``.

Figures come from recorded reference runs.

Getting Started
---------------

Start with a basic run, then explore configuration, energy windows and Y-90.

.. toctree::
   :maxdepth: 1

   basic_simulation
   custom_configuration
   multi_window
   scattwin_vs_penetrate
   y90_emission

Phantoms & CT Conversion
------------------------

Build sample phantoms or prepare CT attenuation maps.

.. toctree::
   :maxdepth: 1

   phantom_library
   density_conversion

Reconstruction Backends
-----------------------

Compare OSEM integrations with STIR, SIRF and PyTomography, or load DICOM data.

.. toctree::
   :maxdepth: 1

   stir_osem
   sirf_osem
   pytomography_osem
   dicom_recipe

MC Scatter & Residual Correction
--------------------------------

Compare scatter scaling and correction methods on shared simulated data.

These examples use a shared NEMA/IEC expectation and three Poisson
realisations. See each page for runtime and method details. Recovery plots
show the sphere-to-background mean ratio relative to the true ratio; error
bars show variation across Poisson realisations.

The reconstruction examples require SIRF and ``phantomgen``; CIL pages also
require CIL. See :doc:`/installation` and :doc:`/phantoms`.

.. toctree::
   :maxdepth: 1

   mc_scatter_osem
   scatter_normalisation
   residual_correction
   cil_scatter
   cil_rdp_svrg

Clinical Y-90
-------------

.. toctree::
   :maxdepth: 1

   y90_ct_conversion
   y90_effective_energy

Synthetic SPECT examples
------------------------

.. toctree::
   :maxdepth: 1

   dual_isotope_cardiac
   spectral_unmixing
   y90_post_radioembolization
