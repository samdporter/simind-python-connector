.. _datasets:

Datasets
========

Y-90 phantom data
-----------------

The real-data pages use a measured Y-90 bremsstrahlung phantom scan and its
matching CT series. ``fetch_y90_phantom()`` locates the dataset directory:

.. code-block:: python

    from simind_python_connector.datasets import fetch_y90_phantom

    data_dir = fetch_y90_phantom()

Because the Y-90 study has no public download yet, set
``SIMIND_CONNECTOR_Y90_DATA`` to your local directory containing:

- ``peak.dcm`` — projection DICOM file;
- ``peak.hs`` and ``peak.s`` — measured projections as Interfile;
- ``umap_zoomed.hv`` and ``umap_zoomed.v`` — vendor attenuation map (used only
  as a registration reference and reconstruction grid);
- ``ctac`` — CT series as a directory of DICOM slices.

``fetch_y90_phantom()`` raises ``RuntimeError`` if ``SIMIND_CONNECTOR_Y90_DATA``
is unset and ``FileNotFoundError`` if any required file is missing.
:doc:`example_pages/dicom_recipe` works with your own DICOM NM file;
:doc:`example_pages/y90_ct_conversion` and
:doc:`example_pages/y90_effective_energy` require this dataset.

Scanner and acquisition
-----------------------

- System: Mediso AnyScan SPECT/CT, MLEGP collimator.
- Energy window: 75–225 keV.
- Acquisition: 120 views × 40 s over 360°, counter-clockwise, non-circular
  orbit (radii mostly near 300 mm).
- Projection matrix: 128 × 128 bins at 4.2578 mm.
- Reconstruction grid: ``umap_zoomed`` (128 × 128 × 128 voxels at 4.2578 mm).
  Its effective photon energy is unknown, so use it for registration only, not
  density conversion.

Truth table
-----------

Known compartment contents at scan time (not decay corrected; ±2% uncertainty
on activity only):

.. list-table::
   :header-rows: 1
   :widths: 30 25 20 25

   * - Compartment
     - Activity (MBq)
     - Mass (g)
     - Concentration (kBq/g)
   * - Liver
     - 156.4 (±2%)
     - 1149.49
     - 136.1
   * - Hot sphere
     - 4.40 (±2%)
     - 8.082
     - 544.4

Total activity is 160.8 MBq, with a sphere-to-liver concentration ratio of 4.0.
