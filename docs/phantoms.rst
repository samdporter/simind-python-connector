Simulate a phantom
==================

``simind_python_connector.phantoms`` defines analytic, library, and voxel
phantoms as Python objects. Simulate them via
``SimindPythonConnector.configure_phantom`` or ``set_phantom`` on
``StirSimindAdaptor`` / ``SirfSimindAdaptor``. Array-based phantoms remain
available via ``configure_voxel_phantom`` (or ``set_source`` / ``set_mu_map``).

- On ``SimindPythonConnector``, ``configure_phantom`` and
  ``configure_voxel_phantom`` overwrite each other (the last call wins).
- On ``StirSimindAdaptor`` and ``SirfSimindAdaptor``, ``set_phantom(...)`` and
  ``set_source(...)`` / ``set_mu_map(...)`` are mutually exclusive: setting both
  raises ``ValueError`` in ``run()``.

Choose an analytic phantom for shapes defined in SIMIND coordinates, a library
phantom for SIMIND's built-in voxel datasets, or a voxel phantom for activity
and density arrays. See :doc:`geometry` for voxel axes and mu-map types and
:doc:`normalisation` for the projection count scale.

Phantom configuration enables Flag 14 so SIMIND writes the required Interfile
headers (Index 14 selects the attenuator shape or voxel-map routine).

.. contents:: On this page
   :local:
   :depth: 1

Coordinates
-----------

Analytic shapes use SIMIND coordinates in **cm**: ``x`` is the patient axis
(feet to head), ``y`` points to the patient's right seen from the feet, and
``z`` points toward the camera at angle 0 (anterior). In the connector's
``(z, y, x)`` arrays, array ``z`` is SIMIND ``-x``, array ``y`` is ``-z``, and
array ``x`` is ``+y``.

Define an analytic phantom
--------------------------

.. code-block:: python

    from simind_python_connector.phantoms import (
        AnalyticPhantom, Ellipsoid, HorizontalCylinder,
    )

    phantom = AnalyticPhantom(
        source=Ellipsoid((4.0, 3.0, 2.0)),
        attenuator=HorizontalCylinder(12.0, (10.0, 10.0)),  # water
        source_shift_cm=(2.0, 1.0, -1.0),
    )
    connector.configure_phantom(phantom)

- ``AnalyticPhantom(source, attenuator=None, source_shift_cm=(0.0, 0.0, 0.0))``:
  ``source_shift_cm`` sets Index 16–18. Supplying an ``attenuator`` (``Box``,
  ``HorizontalCylinder``, or ``VerticalCylinder``) turns Flag 11 (phantom
  interactions) on; ``attenuator=None`` turns Flag 11 off.
- ``Ellipsoid(half_axes_cm)``: source only (Index 15 = 1); ``(x, y, z)`` half-axes
  in cm (Index 2–4).
- ``Box(half_sizes_cm)``: ``(x, y, z)`` half-sizes in cm (Index 15/14 = 2).
- ``HorizontalCylinder(half_length_cm, semi_axes_cm)``: axis along ``x``;
  ``semi_axes_cm=(ry, rz)`` in cm (Index 15/14 = 4).
- ``VerticalCylinder(half_length_cm, semi_axes_cm)``: axis along ``z``;
  ``semi_axes_cm=(rx, ry)`` in cm (Index 15/14 = 3).
- ``PointSource()``: point at origin moved by ``source_shift_cm`` (Index 15 = 5).
- ``CardiacSource(half_dims_cm, orientation_deg=(122.0, 52.0, 0.0), defect=None,
  myocardium_thickness_cm=1.0, plastic_wall_cm=0.2, chamber_length_cm=8.0,
  chamber_diameter_cm=6.1)``: Index 15 = 6 with ``/A1..3``, ``/M1..4``, and
  ``/L1:-999`` when ``defect=None``. Optional ``defect`` takes
  ``CardiacDefect(location_deg, angular_size_deg=30.0, start_from_base_cm=0.6,
  axial_extent_cm=2.0, transgression=1.0, activity_ratio=1.0)`` (``/L1..6``).
- ``MultipleInserts(container, inserts, background=None, mode="background")``:
  Index 15 = 7 (Jaszczak routine); ``container`` is a ``HorizontalCylinder``,
  ``inserts`` is a tuple of ``Insert(size_cm, position_cm, concentration,
  shape="sphere")`` written to ``{prefix}.inp`` (``/IF``). Valid insert shapes
  are ``"sphere"``, ``"horizontal_rod"``, ``"rectangular_rod"``,
  ``"hexagonal_rod"``, ``"vertical_rod"``, and ``"cone"``. ``concentration > 0``
  is relative and ``< 0`` is absolute MBq/cc; ``mode`` is ``"background"``,
  ``"hot"`` (``/HO``), or ``"cold"`` (``/CO``), with optional ``background``
  (``/BG``).

Use a built-in SIMIND phantom
-----------------------------

``LibraryPhantom.ZUBAL_TORSO``, ``ZUBAL_BRAIN``, ``ZUBAL_WHOLE_BODY``, and
``NEMA_IQ`` select SIMIND's built-in voxel phantoms via ``/FZ:phantom`` (the
connector copies ``phantom.zub`` into the run directory). Flag 15 is enabled
so SIMIND writes the aligned density (requires Flag 11 on in the base config).

Build a voxel phantom
---------------------

``VoxelPhantom(activity_mbq, density_g_cm3, voxel_size_mm, masks={})`` holds
3D ``(z, y, x)`` arrays (activity in MBq/voxel and water-equivalent density in
g/cm\ :sup:`3`) and ``(z, y, x)`` voxel sizes in mm. Because its total activity
is known, ``configure_phantom(..., time_per_projection_s=1.0)`` (and
``set_phantom(..., time_per_projection_s=1.0)``) sets SIMIND Index 25
automatically (defaulting to ``1.0`` s per projection).

``nema_iec_phantom`` builds a NEMA/IEC body phantom as a ``VoxelPhantom`` via
`phantomgen <https://github.com/varzakis/phantomgen>`_ (install with
``pip install "phantomgen @ git+https://github.com/varzakis/phantomgen"``):

.. code-block:: python

    from simind_python_connector.phantoms import nema_iec_phantom

    phantom = nema_iec_phantom((128, 128, 128), (4.0, 4.0, 4.0), preset="pet")
    adaptor.set_phantom(phantom, time_per_projection_s=20.0)

``phantomgen`` uses ``(Z, Y, X)`` arrays with the cylinder axis along ``Z``,
matching connector ``(z, y, x)`` order directly; its flat side (``+Y``) maps to
SIMIND ``-z`` (posterior). Density is normalised to the median mu of the
background fill, making it water-equivalent regardless of the energy used in
``phantomgen``.

Get ground-truth images
-----------------------

``voxelise(phantom, shape_zyx, voxel_size_mm, supersample=1)`` samples an
``AnalyticPhantom`` onto a centred ``(z, y, x)`` grid, returning
``(activity_weights, attenuator_fraction)``. It returns relative source
weights (not calibrated MBq/voxel) and supports ellipsoids, boxes, both
cylinders, point sources (nearest voxel), and ``sphere``, ``horizontal_rod``,
``rectangular_rod``, and ``vertical_rod`` inserts (with ``size_cm`` as
half-dimensions along ``x, y, z``). ``hexagonal_rod``, ``cone``, and
``CardiacSource`` raise ``NotImplementedError``.

On ``StirSimindAdaptor`` and ``SirfSimindAdaptor``,
``get_ground_truth(image_template)`` returns ``(activity, mu)`` as native
images with ``mu`` in cm\ :sup:`-1` at ``abs(Index 1)``:

.. list-table::
   :header-rows: 1

   * - Phantom
     - Activity
     - ``mu`` (cm\ :sup:`-1` at ``abs(Index 1)``)
   * - ``VoxelPhantom``
     - ``activity_mbq`` (template grid must match within ``1e-3`` mm)
     - ``density_g_cm3 * mu_water``
   * - ``AnalyticPhantom``
     - relative weights from ``voxelise`` (not MBq/voxel)
     - ``mu_water`` inside attenuator
   * - ``LibraryPhantom``
     - ``None`` (not available)
     - SIMIND's aligned density ``* mu_water`` on SIMIND's grid (after ``run()``)
