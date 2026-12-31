simind-python-connector Documentation
=====================================

``simind-python-connector`` runs the SIMIND Monte Carlo SPECT simulator from
Python and returns projections as NumPy arrays or native STIR, SIRF, and
PyTomography objects.

.. important::

   The licensed SIMIND executable, ``smc_dir`` and manual are **not included**
   in this package or its container images. Obtain and install SIMIND
   separately from the `official SIMIND
   downloads page <https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads>`_.
   The Python package alone cannot run a simulation; see :doc:`installation` to
   configure a matching executable and ``smc_dir``.

Start with :doc:`installation` to pair the package with your SIMIND binary,
then see :doc:`usage` for the core API and adaptor workflows.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   intro
   installation
   usage
   tutorial

.. toctree::
   :maxdepth: 2
   :caption: User Guides

   geometry
   normalisation
   phantoms
   backends
   adaptors
   reconstruction

.. toctree::
   :maxdepth: 2
   :caption: Examples & Data

   example_pages/index
   datasets
   simind_validation

.. toctree::
   :maxdepth: 1
   :caption: Reference & Development

   api
   testing
   contributing
   changelog

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
