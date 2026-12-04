Examples Index
==============

Runnable tutorials for the SIMIND Python connector, organized by focus area.

Directories
-----------

- :doc:`getting_started <../auto_examples/getting_started/index>`: Basic simulations, multi-window acquisitions, custom configurations, and density conversions.
- :doc:`backends <../auto_examples/backends/index>`: OSEM reconstructions using external frameworks (STIR, SIRF, PyTomography).
- :doc:`phantoms <../auto_examples/phantoms/index>`: Built-in phantom library generation and reconstruction.
- :doc:`mc_scatter <../auto_examples/mc_scatter/index>`: Monte Carlo scatter simulation, scatter normalisation, and residual scatter correction.
- :doc:`cil <../auto_examples/cil/index>`: Advanced regularised reconstruction using the Core Imaging Library (CIL).
- :doc:`real_data <../auto_examples/real_data/index>`: Processing and energy scaling with real clinical data.

Running Examples
----------------

Run any example directly as a standard Python script from the repository root:

.. code-block:: bash

   python examples/getting_started/plot_01_basic_simulation.py

Output files are written to the directory specified by the ``SIMIND_EXAMPLES_OUTPUT`` environment variable (defaults to a temporary directory if unset).

Prerequisites
-------------

Running examples requires the optional examples dependencies:

.. code-block:: bash

   pip install "simind-python-connector[examples]"
