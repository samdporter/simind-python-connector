DICOM projection recipe
=======================

Load a clinical DICOM NM projection file into STIR, SIRF, or PyTomography
without running SIMIND.

STIR and SIRF
-------------

Requires ``pydicom`` plus either ``stir`` (for ``backend="stir"``) or
``sirf.STIR`` (for ``backend="sirf"``):

.. code-block:: python

   from simind_python_connector.builders import STIRSPECTAcquisitionDataBuilder
   from simind_python_connector.utils import get_array

   for backend in ("stir", "sirf"):
       builder = STIRSPECTAcquisitionDataBuilder(backend=backend)
       builder.update_header_from_dicom("/path/to/peak.dcm")
       acquisition = builder.build(output_path=f"projection_{backend}")
       projection = get_array(acquisition)

Both return arrays shaped ``(1, axial, view, bin)`` in the original DICOM
frame order. Passing ``output_path`` writes ``<output_path>.hs`` and
``<output_path>.s`` to disk (omitting it uses a temporary directory).

``build()`` assumes a single energy window; for multi-window clinical SPECT
DICOMs, use ``builder.build_multi_energy(output_path_base="projection")``,
which splits frames per window (using ``EnergyWindowVector`` when present) and
returns one acquisition object per window.

PyTomography
------------

Requires ``pytomography`` and ``torch``:

.. code-block:: python

   from pytomography.io.SPECT import dicom

   projections = dicom.get_projections("/path/to/peak.dcm", index_peak=0)

PyTomography returns ``(view, bin, axial)`` and sorts views by detector angle
``(gantry angle + 180) mod 360``. For a 360-degree acquisition of ``N`` views,
PyTomography view ``k`` corresponds to DICOM frame ``(k + N/2) mod N``. To
display view ``k`` head-end up, use ``imshow(projections[k].T, origin="lower")``.

See :doc:`/geometry` for full axis and start-angle conventions across backends.
