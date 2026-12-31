Examples
========

Install the plotting dependencies with:

.. code-block:: bash

   pip install "simind-python-connector[examples]"

Start with :doc:`/tutorial` for a four-view simulation. For a plotted
comparison of two random seeds, follow :doc:`basic_simulation`.
To try an example without SIMIND, use
:doc:`custom_configuration` or :doc:`density_conversion`.

Scripts write to ``output/`` by default. Set ``SIMIND_EXAMPLES_OUTPUT`` to
change the destination. Figures on these pages come from reference runs.

.. _example-checkout:

Examples 11–15 and 17 import shared helpers. Follow the
:ref:`checkout instructions <examples-checkout>` and run the command on each
page from the repository root.

.. contents:: On this page
   :local:
   :depth: 1

Getting Started
---------------

.. toctree::
   :maxdepth: 1

   basic_simulation
   custom_configuration
   multi_window
   scattwin_vs_penetrate
   y90_emission

Phantoms & CT Conversion
------------------------

.. toctree::
   :maxdepth: 1

   phantom_library
   density_conversion

Reconstruction Backends
-----------------------

.. toctree::
   :maxdepth: 1

   stir_osem
   sirf_osem
   pytomography_osem
   dicom_recipe

.. _shared-nema:

MC Scatter & Residual Correction
--------------------------------

The five correction tutorials share a 60-view NEMA/IEC simulation with known
activity, an 8:1 hot-to-background ratio, and three paired Poisson
realisations. Generating the shared expectation takes roughly an hour with
eight MPI processes; later tutorials reuse that output.

Recovery is defined as the sphere-to-background mean ratio divided by the true
ratio. Partial-volume effects at mask edges lower even the truth image's score
in the recovery plots, and error bars represent Poisson variation rather than
Monte Carlo uncertainty.

These five examples require SIRF, ``phantomgen``, :ref:`MPI <mpi-execution>`
and the :ref:`repository checkout <example-checkout>`. Install CIL for the
last two. See :doc:`/installation` and :doc:`/backends`.

.. toctree::
   :maxdepth: 1

   mc_scatter_osem
   scatter_normalisation
   residual_correction
   cil_scatter
   cil_rdp_svrg

Measured Y-90 phantom
---------------------

Both pages require the :doc:`restricted phantom dataset </datasets>`.

.. toctree::
   :maxdepth: 1

   y90_ct_conversion
   y90_effective_energy

Synthetic SPECT examples
------------------------

.. toctree::
   :maxdepth: 1

   dual_isotope_cardiac
   y90_post_radioembolization
