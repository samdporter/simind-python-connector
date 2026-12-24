.. _api:

API Documentation
=================

Top-Level Package
-----------------

.. automodule:: simind_python_connector
   :members:
   :undoc-members:
   :show-inheritance:

Core and Types
--------------

.. automodule:: simind_python_connector.core.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.core.types
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.core.executor
   :members:
   :undoc-members:
   :show-inheritance:

Builders
--------

.. automodule:: simind_python_connector.builders
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.builders.acquisition_builder
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.builders.image_builder
   :members:
   :undoc-members:
   :show-inheritance:

Connectors and Adaptors
-----------------------

.. automodule:: simind_python_connector.connectors.base
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.connectors.python_connector
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.connectors.stir_adaptor
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.connectors.sirf_adaptor
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.connectors.pytomography_adaptor
   :members:
   :undoc-members:
   :show-inheritance:

Converters
----------

.. automodule:: simind_python_connector.converters.attenuation
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.converters.simind_to_stir
   :members:
   :undoc-members:
   :show-inheritance:

Normalisation
-------------

.. automodule:: simind_python_connector.normalisation
   :members:
   :undoc-members:
   :show-inheritance:

Reconstruction with SIMIND corrections
--------------------------------------

.. automodule:: simind_python_connector.recon.updates
   :members:

.. automodule:: simind_python_connector.recon.projector
   :members:

.. automodule:: simind_python_connector.recon.corrections
   :members:

.. automodule:: simind_python_connector.recon.cil
   :members:

.. automodule:: simind_python_connector.recon.osem
   :members:

.. automodule:: simind_python_connector.recon.diagnostics
   :members:

Phantoms
--------

.. automodule:: simind_python_connector.phantoms
   :members:

Emission Spectra and Transport
------------------------------

.. automodule:: simind_python_connector.physics
   :members:
   :exclude-members: EmissionSpectrum
   :show-inheritance:

.. autoclass:: simind_python_connector.physics.EmissionSpectrum
   :members:
   :exclude-members: name, energies_kev, yields_per_decay, mode, bin_width_kev, metadata

Bremsstrahlung Calculator
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: simind_python_connector.isd_calculator
   :members:

Y-90
~~~~

.. automodule:: simind_python_connector.y90
   :members:
   :show-inheritance:

Datasets and Data
-----------------

.. automodule:: simind_python_connector.datasets
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.data
   :members:
   :undoc-members:
   :show-inheritance:

Utilities
---------

.. automodule:: simind_python_connector.utils.simind_utils
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: simind_python_connector.utils.interfile
   :members:
   :undoc-members:
   :show-inheritance:
