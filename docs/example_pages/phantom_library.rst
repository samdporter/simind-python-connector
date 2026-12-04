Phantom library
===============

Build and inspect two phantoms on a ``GRID = (48, 48, 48)`` volume with
``7.0 mm`` isotropic voxels and ``supersample=4``, without running SIMIND.
Requires ``simind-python-connector`` and Matplotlib; ``nema_iec_phantom`` also
requires ``phantomgen`` (see :doc:`/phantoms`), whereas ``AnalyticPhantom``
and ``voxelise`` work standalone.

Download the script: :download:`plot_09_phantom_library.py
</examples/phantoms/plot_09_phantom_library.py>`.

.. figure:: /_static/examples/phantom_library/phantom_library.png
   :alt: Central Jaszczak source slice and hottest NEMA activity slice
   :width: 100%

   Figure 1. Left: central slice of the voxelised Jaszczak phantom (relative
   weights). Right: hottest slice of the NEMA/IEC body phantom (MBq/voxel).
   Both panels use inverted greyscale with independent intensity scales and no
   colorbars.

Outputs
-------

``voxelise(jaszczak, GRID, VOXEL_MM, supersample=4)`` builds the analytic
Jaszczak phantom (background ``1.0``, six spherical inserts at ``8.0``),
returning relative source weights and a water-equivalent attenuator fraction
in ``[0, 1]``.

``nema_iec_phantom(GRID, VOXEL_MM, preset="pet", supersample=4)`` returns a
``VoxelPhantom`` carrying calibrated ``activity_mbq`` (MBq/voxel),
water-equivalent ``density_g_cm3``, and named region ``masks`` (hot spheres,
cold spheres, background, and the central cold lung insert visible as the
white circle in Figure 1).
