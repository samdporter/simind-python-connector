Examples
========

Install the plotting dependencies with:

.. code-block:: bash

   pip install "simind-python-connector[examples]"

Examples that run SIMIND also require a separate SIMIND installation; see
:doc:`/installation`. Download any runnable script from its page and execute it
directly with ``python <script>.py``. Scripts write outputs under
``$SIMIND_EXAMPLES_OUTPUT`` (defaulting to ``output/``).

Figures come from recorded reference runs.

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

Install SIRF and ``phantomgen`` as described in :doc:`/installation` and
:doc:`/phantoms`; the CIL tutorials also require CIL.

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
