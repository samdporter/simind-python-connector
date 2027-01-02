DICOM projection recipe
=======================

Load a clinical DICOM NM projection file into STIR, SIRF, or PyTomography
without running SIMIND.

STIR and SIRF
-------------

Requires ``pydicom`` and either ``stir`` or ``sirf.STIR``. Choose the installed
backend in the builder (shown here with STIR):

.. code-block:: python

   from simind_python_connector.builders import STIRSPECTAcquisitionDataBuilder
   from simind_python_connector.utils import get_array

   builder = STIRSPECTAcquisitionDataBuilder(backend="stir")
   builder.update_header_from_dicom("/path/to/peak.dcm")
   acquisition = builder.build(output_path="projection")
   projection = get_array(acquisition)

Use ``backend="sirf"`` to select SIRF instead.

Both return arrays shaped ``(1, axial, view, bin)`` in the original DICOM
frame order. With ``output_path``, the builder writes ``.hs`` and ``.s`` files;
otherwise it uses a temporary directory.

``build()`` assumes one energy window. For multi-window data, call
``build_multi_energy(output_path_base="projection")``; it returns one
acquisition per window and uses ``EnergyWindowVector`` when present.

Frame timing uses ``ActualFrameDuration`` and each rotation's
``NumberOfFramesInRotation``. An explicit ``AcquisitionDuration`` (seconds)
takes precedence. The Interfile ``image duration (sec) [1]`` records total
elapsed duration; it is omitted when multiple heads or windows make frame
concurrency unclear.

For split windows, the builder assigns full duration only when
``RotationVector`` and ``AngularViewVector`` establish that the window covers
every exposure position. If coverage is unclear, it omits per-window duration
rather than assuming sequential or simultaneous acquisition.

PyTomography
------------

Requires ``pytomography`` and ``torch``:

.. code-block:: python

   from pytomography.io.SPECT import dicom

   projections = dicom.get_projections("/path/to/peak.dcm", index_peak=0)

PyTomography returns ``(view, bin, axial)`` and sorts views by detector angle
``(gantry angle + 180) mod 360``. For a regular, even-view, 360-degree,
single-rotation acquisition of ``N`` views, view ``k`` maps to DICOM frame
``(k + N/2) mod N``. To display view ``k`` head-end up, use
``imshow(projections[k].T, origin="lower")``.

See :doc:`/geometry` for full axis and start-angle conventions across backends.
