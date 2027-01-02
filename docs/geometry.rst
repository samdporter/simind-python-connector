Geometry Considerations
=======================

Conventions across SIMIND, STIR/SIRF, and PyTomography
------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 16 24 14 20

   * - Component
     - Image axes
     - Projection axes
     - Units
     - Start angle
   * - ``SimindPythonConnector``
     - ``(z, y, x)``
     - ``(view, axial, bin)`` (raw Interfile via ``simind_python_connector.utils.interfile``)
     - cm (config), mm (API inputs)
     - SIMIND convention in ``.h00``; STIR convention in ``.hs``
   * - ``StirSimindAdaptor`` / ``SirfSimindAdaptor``
     - ``(z, y, x)``
     - ``(tof, axial, view, bin)``; view 0 is ``arr[0, :, 0, :]``
     - mm
     - ``(SIMIND + 180) mod 360``
   * - ``PyTomographySimindAdaptor``
     - ``(x, y, z)``
     - ``(view, bin, axial)`` (axial reversed)
     - mm (``voxel_size_mm``)
     - ``.h00`` (SIMIND) when PyTomography installed, else ``.hs`` (STIR)

PyTomography ``.h00`` vs ``.hs`` headers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When PyTomography is installed, ``PyTomographySimindAdaptor.get_output_header_path``
returns SIMIND's ``.h00`` header (SIMIND's start-angle convention), which
``pytomography.io.SPECT.simind.get_metadata`` expects. Without PyTomography, it
falls back to the converted ``.hs`` header. Never pass converted ``.hs`` headers
to PyTomography: their start angle is STIR's (``(SIMIND + 180) mod 360``),
which rotates reconstructions 180° about ``z``. ``get_output_metadata`` reads
the ``.hs`` header and therefore reports STIR's start angle.

DICOM-to-PyTomography frame and display mapping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``pytomography.io.SPECT.dicom.get_projections`` returns ``(theta, r, z)``
with views sorted by PyTomography's detector angle ``(gantry angle + 180) mod 360``
and ``z`` running from the bottom DICOM row upward. For a regular, single 360°
rotation with an even number ``N`` of views, PyTomography view ``k`` corresponds
to DICOM frame ``(k + N/2) mod N``.
By contrast, STIR/SIRF projections built via
``STIRSPECTAcquisitionDataBuilder.update_header_from_dicom`` preserve DICOM
frame, row, and column order (``arr[0, row, frame, col]``).

- To display a PyTomography view head-up: ``imshow(proj[k].T, origin="lower")``.
- View 0 in PyTomography and view 0 in STIR/SIRF are different physical angles;
  compare projections by angle, not by index.
- Keep PyTomography object tensors in ``(x, y, z)`` end-to-end (input ->
  system matrix -> reconstruction) and pass projections straight into
  reconstruction without manual flips. Connector internals convert ``(x, y, z)``
  to SIMIND ``(z, y, x)`` (reversing ``z``) when writing ``.smi``/``.dmi`` files.

Units and Voxel Geometry
------------------------

SIMIND parameters are configured in **cm**, while STIR/SIRF geometries use
**mm**. Connectors convert voxel sizes internally (for example, runtime switch
``PX`` is written in cm). STIR/SIRF adaptors read voxel sizes in ``(z, y, x)``
order—SIRF from ``voxel_sizes()``, STIR from 1-based ``get_grid_spacing()``
(``[1]`` is ``z``).

- **Axis centring**: SIMIND centres the phantom on the rotation axis, so source
  and mu-map images must be centred on the axis (as SIRF/STIR SPECT images are).
  With the default map orientation, the map columns and rows correspond to
  SIMIND's y and z axes. Index 31 gives the density pixel size in cm. The
  source pixel size defaults to Index 31 and can be overridden with ``/PX``.

  The V9 centring offsets below are an empirical connector compatibility
  workaround, not a prescription in the manual. The manual defines the
  relevant input indices (pp. 13, 15–17). V9 offsets require the default map
  orientation: ``DI=0``, density Index 32 = 0, and no ``OR`` override. For
  connector-managed voxel maps, source shifts ``(+PX, -PX)`` cm are added to
  Indices 17 and 18, and density shifts ``(+Index31/2, -Index31/2)`` cm to
  Indices 36 and 37. Configuration-defined maps are centered only when the
  corresponding component's shifts are zero (source Indices 16–18; density
  Indices 36, 37, 39); ``center_config_voxel_maps=False`` disables this.
  Default-orientation library maps are eligible too. Density offsets for
  configuration-defined and library maps require Flag 11; connector-managed
  voxel maps receive the offset regardless. V8 receives no V9 offsets, and
  non-default orientation on connector-managed voxel maps warns that geometry
  may not match. With ``/PU``, source shifts use pixel units and remain the
  caller's responsibility.
- **Voxel shape**: Slice thickness may differ from in-plane pixel size (set via
  ``TH`` and ``PX``), but in-plane pixels must be square because Index 31 and
  ``PX`` take a single value. Slices themselves can be non-square: columns
  (``x``, Index 78/79) and rows (``y``, Index 81/82) are configured independently.
- **Native input validation**: ``StirSimindAdaptor`` and ``SirfSimindAdaptor``
  require matching shapes between ``source`` and ``mu_map``, voxel sizes and
  origins matching within ``1e-3`` mm, and direction matrices matching within
  ``1e-6``.

Mu-map types and Flag 11
~~~~~~~~~~~~~~~~~~~~~~~~

``mu_map_type`` and ``mu_map_energy_kev`` are passed to
``SimindPythonConnector.configure_voxel_phantom`` or the adaptor constructors
(``StirSimindAdaptor``, ``SirfSimindAdaptor``, ``PyTomographySimindAdaptor``):

- ``"attenuation"`` (default): linear attenuation in cm\ :sup:`-1` at
  ``mu_map_energy_kev`` (defaults to ``abs(Index 1)``). In isotope/``.isd``
  mode Index 1 is negative; if it is a placeholder such as ``-1``, the default
  energy is therefore 1 keV, not the spectrum's effective energy. Pass
  ``mu_map_energy_kev`` explicitly or use ``"density"`` / ``"hu"``.
  ``get_ground_truth`` warns when its default energy is below 10 keV.
- ``"density"``: mass density in g/cm\ :sup:`3`.
- ``"hu"``: CT Hounsfield units, converted via the Schneider2000 model
  (``hu_to_density_schneider``).

``configure_voxel_phantom`` converts ``mu_map`` to a non-zero ``.dmi`` density
map **only when Flag 11 (phantom interactions) is enabled**; when Flag 11 is off,
it writes an all-zero density map.

Simulating a Measured Acquisition
---------------------------------

Pass a measured SIRF ``AcquisitionData``, STIR ``ProjData``, or ``.hs`` header
path to ``set_template()`` on ``SirfSimindAdaptor`` or ``StirSimindAdaptor`` to
run SIMIND in that exact geometry:

.. code-block:: python

    adaptor.set_template(measured)
    outputs = adaptor.run()
    difference = outputs["tot_w1"] - measured   # matching geometry

``set_template()`` maps the template geometry to SIMIND settings via
``adaptor.python_connector.configure_acquisition(...)``:

.. list-table::
   :header-rows: 1

   * - SIMIND setting
     - Value from template
   * - Index 29
     - Number of projections
   * - Index 30
     - Extent of rotation (positive for CW, negative for CCW)
   * - Index 41
     - ``(start angle + 180) mod 360``
   * - Index 12
     - ``radius_mm / 10`` (cm) for circular orbits; ``mean(radii_mm) / 10`` for
       non-circular orbits (per-view radii are written to
       ``{prefix}_acquisition.cor``, which overrides Index 12)
   * - Index 42
     - ``1`` (no phantom contouring)
   * - Index 28
     - ``bin_size / 10`` (cm); bin and axial sizes must match within ``1e-3`` mm
   * - Index 76, 77
     - Number of bins, number of axial positions

Without a template, projection sampling (Index 28, 76, 77) comes from the base
config. Configuring a phantom never changes projection sampling, so ensure the
projection FOV covers the phantom; ``run()`` warns if the phantom exceeds it.

Editing projection settings with ``add_config_value()`` after ``set_template()``
usually overrides the template, causing ``run()`` to warn and return raw
converted SIMIND headers instead of template-copied headers. Exception: on a
non-circular template, the stored ``.cor`` orbit file still overrides Index 12;
to switch back to a circular orbit, call
``adaptor.python_connector.configure_acquisition(...)`` with a circular
``ProjectionGeometry`` or pass a circular template to ``set_template()``.

``ProjectionGeometry.time_per_projection_s`` reflects the header's frame
duration. Nothing applies it automatically—pass it explicitly to
``set_activity(activity_mbq, time_per_projection_s=...)`` if you want Index 25
to use it.

When no tracked setting (Index 12, 28, 29, 30, 41, 76, or 77) has changed after
``set_template()``, ``run()`` checks the produced SIMIND geometry against the
template before writing outputs under a copy of the template header:

.. list-table::
   :header-rows: 1

   * - Field
     - Tolerance
   * - projections, bins, axial positions, direction
     - exact match
   * - extent of rotation
     - 0.5° (up to 360.5° accepted and clamped to 360° for SIMIND)
   * - start angle
     - 0.5° (modulo 360°)
   * - bin and axial size
     - ``1e-3`` mm
   * - radius (or each per-view radius)
     - 0.5 mm

Oblique photons away from 0 degrees
-----------------------------------

SIMIND 8.0 and 9.1 beta (builds of 15 and 23 December 2026) attenuate photons
that leave a voxel phantom at a large angle to the camera axis along the wrong
azimuth, at every camera angle except SIMIND's 0 degrees (180 degrees in STIR).
At SIMIND's 180 degrees the pattern is mirrored. Near-axis photons are
unaffected. It matters with septal penetration and collimator scatter (Index
53 = 1) of high-energy photons, for example from Y-90, Ac-225 or I-131, and less
for Lu-177.

``connector.run(rotate_views=True)`` avoids this by rotating the maps and
running each view at SIMIND's 0 degrees. It needs a voxel phantom, and also
works on the STIR and SIRF adaptors and as
``SimindProjector(..., rotate_views=True)``. It requires
default orientation (``DI=0``, density Index 32 = 0, no ``OR``), zero source
shifts (Indices 16–18), zero density shifts (Indices 36, 37, 39), and a phantom
inside the maps' inscribed cylinder. Runtime geometry overrides ``12``, ``29``,
``30``, ``41``, ``PR``, ``DI``, ``FD``, ``FS``, ``OR`` and ``PU`` are rejected;
so are MPI and a caller-supplied ``orbit_file``. Acquisition-derived radii and
SIMIND's automatically contoured orbit are handled internally.

Rotation redistributes each source voxel square by overlap area. Constant
values are preserved only in fully covered pixels; uncovered pixels are zero,
so the rotated map's range includes zero. Source integer weights are rounded
with largest remainders to preserve the total; density is area-interpolated and
then integer-rounded. Source weight and attenuator material above 100 mg/cm³
that would be lost at the rectangular boundary are rejected; low-density air
may be clipped. Pad the phantom within a larger map. Each view starts SIMIND
once (about 4 s extra), with seed ``RR`` (default 1) plus the view number; keep
seeds below 100, as larger seeds start slowly. An automatically contoured orbit
can give radii slightly different from an ordinary run.
