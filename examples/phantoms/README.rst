Phantom library
---------------

Build and inspect analytic and voxelised phantoms with the built-in library.

- ``plot_09_phantom_library.py``: Build and plot Jaszczak and NEMA/IEC phantoms (no SIMIND run).

Prerequisites
-------------

Requires the connector and Matplotlib. The NEMA/IEC phantom also needs
``phantomgen``; no SIMIND executable is needed by this example.

.. code-block:: bash

   pip install "simind-python-connector[examples]"
