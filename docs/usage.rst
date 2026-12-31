.. _usage:

Configure a Python simulation
=============================

Start with :doc:`tutorial`. The snippets below use its ``connector`` and
``outputs``. Apply configuration changes **before** calling ``connector.run()``.
For native backend objects, see :doc:`adaptors`.

.. contents:: On this page
   :local:
   :depth: 1

Choose a scanner and output files
---------------------------------

List bundled presets with ``configs.list()`` and load one with
``configs.get("Example.yaml")``. You can also pass a path to your own
``.yaml`` or ``.smc`` file. See :doc:`example_pages/custom_configuration`.

Use lowercase letters, digits and underscores for ``output_prefix``. Start
with a letter or digit. The limit is **15 characters** with
``set_energy_windows()`` and 47 otherwise.

Supply a voxel phantom
----------------------

``configure_voxel_phantom(source, mu_map, voxel_size_mm=4.0)`` writes
``{output_prefix}_src.smi`` and ``{output_prefix}_dns.dmi``.

- Use matching 3D arrays in ``(z, y, x)`` order. A single-voxel volume is invalid.
- Supply one voxel size in mm or a ``(z, y, x)`` tuple with equal x and y spacing.
- Set ``mu_map_type`` to match your input.

.. list-table::
   :header-rows: 1

   * - ``mu_map_type``
     - Input values
   * - ``"attenuation"`` (default)
     - Linear attenuation in cm⁻¹ at ``mu_map_energy_kev`` (default ``abs(Index 1)``)
   * - ``"density"``
     - Mass density in g/cm³
   * - ``"hu"``
     - CT Hounsfield units, converted with ``hu_to_density_schneider``

For a standalone conversion, see :doc:`example_pages/density_conversion`.
For analytic, library or typed voxel phantoms, use ``configure_phantom()``
instead (see :doc:`phantoms`). The last phantom configuration takes effect.

Set histories and counts
------------------------

**Photon histories** control Monte Carlo precision. For an approximate
budget per view, pass ``target_photons_per_projection`` to the constructor.
It selects the scale and ``NN`` automatically unless you override ``NN`` at
runtime.

For manual control, set ``quantization_scale`` on the constructor. The peak
source weight is
``32767 * quantization_scale`` before rounding. Its range is ``(0, 1]`` and
its default is ``500 / 32767``. A nonzero source that rounds entirely to
zero raises ``ValueError``. Increase the scale to 1 before increasing
the integer history multiplier ``NN`` above 1. SIMIND truncates runs with ``NN < 1``.

**Counts** depend on activity and time per view. For example, to simulate
100 MBq for 10 seconds per view, call
``connector.set_activity(100, time_per_projection_s=10)``. This sets Index 25
to 1,000 MBq·s per view without changing the history budget. For a
``VoxelPhantom``, ``configure_phantom()`` uses the sum of voxel activities
and defaults to one second per view. See :doc:`normalisation`.

Set the acquisition geometry
----------------------------

Change a single index with ``connector.add_config_value(29, 60)`` for 60
views. To set the full detector geometry, pass a ``ProjectionGeometry``.

.. code-block:: python

    from simind_python_connector.utils.interfile import ProjectionGeometry

    geometry = ProjectionGeometry(
        num_projections=60,
        extent_deg=360.0,
        direction="CCW",
        start_angle_deg=0.0,
        radius_mm=200.0,
        radii_mm=None,
        num_bins=128,
        num_axial=128,
        bin_size_mm=4.42,
        axial_size_mm=4.42,
        image_duration_s=1200.0,
    )
    connector.configure_acquisition(geometry)

If per-view ``radii_mm`` vary across projections, ``run()`` writes a ``.cor``
orbit file automatically unless an explicit ``orbit_file`` is supplied in
``RuntimeOperator``.

Choose energy windows and scoring
----------------------------------

Set Index 84 with the ``scoring_routine`` argument when configuring a voxel phantom.
Omit it to keep the preset’s routine.

- **SCATTWIN (1)** uses ``set_energy_windows(lower_bounds, upper_bounds,
  scatter_orders)``. For example, ``connector.set_energy_windows([126], [154], [0])``
  selects 126–154 keV, order 0. An explicit ``FW`` switch overrides the generated
  ``{output_prefix}.win``. See :doc:`example_pages/multi_window`.
- **DUMMY (0)** and **PENETRATE (4)** use a single window spanning all
  windows in the file.

Leave Index 83 at zero to control scatter order, including primary-only
runs (``SC=0``). An energy cutoff sets the maximum scatter order to 10
(SIMIND v9 manual, pp. 21–22).

The connector rejects LIST_MODE (2) and FORCED_COLLIMATION (3) because
they do not produce Interfile projections. See
:doc:`example_pages/scattwin_vs_penetrate`.

.. _component-outputs:

Read total, primary and scatter projections
-------------------------------------------

SCATTWIN defaults to ``CA=0`` (total only). Set
``connector.add_runtime_switch("CA", 2)`` to request primary and scatter
on both tested versions. With ``CA=1``, v8 writes scatter and v9 does not.
See :ref:`simind-version-compatibility` for all native components (SIMIND v9 manual, p. 66).

``run()`` returns a dictionary of ``ProjectionResult`` objects. Window numbers
start at 1. For example, ``outputs["tot_w1"]`` contains the first window's total.

- ``.projection`` is a NumPy array ordered as ``(view, axial, bin)``.
- ``.header_path`` and ``.data_path`` point to the Interfile ``.hs`` header and
  binary data.
- ``.metadata`` contains the parsed header fields. For order-0 windows,
  ``"derived"`` marks a missing primary (``pri_w1``) or scatter (``sca_w1``)
  computed by subtracting the other component from the total.

Override switches for one run
------------------------------

Use ``add_runtime_switch()`` for persistent settings. In the tutorial,
``FI`` selects the isotope, ``CC`` the collimator, ``NN`` the history
multiplier and ``RR`` the random seed. Keep seeds below about 100 because
large seeds slow down SIMIND. Pass a ``RuntimeOperator``
to override them for one run or supply an existing ``orbit_file``.

.. code-block:: python

    from simind_python_connector import RuntimeOperator

    outputs = connector.run(RuntimeOperator(switches={"RR": 43}))

Invalid inputs raise ``ValueError`` or ``FileNotFoundError`` before managed
files are written or previous outputs are cleared. SIMIND execution errors raise
``SimulationError``.

.. _mpi-execution:

Run with MPI
------------

Use ``connector.set_mpi(4)`` for four processes or ``connector.set_mpi(None)``
to return to serial execution. Supply a positive Python or NumPy integer.
Booleans, floats and strings are invalid.

MPI requires ``mpirun`` and ``simind_mpi``. The connector checks
``SIMIND_MPI_BIN``, then looks beside ``SIMIND_BIN`` and on ``PATH``.

**Replicate all views** (default). Each rank simulates every view and
SIMIND sums the results. Remove any fixed ``RR`` from the tutorial before
using multiple ranks. The connector rejects it to prevent duplicate
histories. Without ``RR``, rank ``r`` uses seed ``r + 1``, starting at rank 0.

**Split views** with ``connector.set_mpi(4, split_projections=True)`` (``/MP``).
Index 29 must be divisible by the process count. A fixed ``RR`` is allowed.
The connector rejects PENETRATE in this mode because only the primary
rank's projections would be written.

.. _isotope-examples:

Y-90 and Several Isotopes
-------------------------

.. code-block:: python

    import numpy as np
    from simind_python_connector import SimindPythonConnector, configs, physics, y90

    source = np.zeros((32, 32, 32))
    source[16, 16, 16] = 1
    density = np.ones_like(source)  # water, g/cm³

Y-90
~~~~

.. code-block:: python

    sim = SimindPythonConnector(
        configs.get("Example.yaml"), "output/y90", "y90",
        target_photons_per_projection=100_000,
    )
    y90.configure_y90_simind(
        sim, source=source, density=density, voxel_size_mm=4.0,
        activity_mbq=100.0, time_per_projection_s=20.0, collimator="ma-megp",
    )
    projection = sim.run()["tot_w1"].projection

This moves external bremsstrahlung away from the decay; see
:doc:`example_pages/y90_emission`.

Several isotopes
~~~~~~~~~~~~~~~~

Give each isotope a SIMIND isotope file and, if needed, its own activity map. Here,
40% of the Bi-213 has moved away from the Fr-221:

.. code-block:: python

    bi213 = 0.6 * source
    bi213[16, 16, 22] = 0.4


    def simulate(name, activity, spectrum, activity_mbq):
        sim = SimindPythonConnector(
            configs.get("Example.yaml"), "output/ac225", name,
            target_photons_per_projection=100_000,
        )
        sim.configure_voxel_phantom(activity, density, 4.0, mu_map_type="density")
        sim.set_activity(activity_mbq, time_per_projection_s=20.0)
        physics.configure_simind_spectrum(
            sim, spectrum, window_low_kev=[196, 396], window_high_kev=[240, 484],
            collimator="ma-hegp",
        )
        return sim.run()


    result = physics.run_multi_component(
        simulate,
        [
            physics.EmissionComponent("fr221", "fr221"),
            physics.EmissionComponent("bi213", "bi213", bi213),
        ],
        source, density, (4.0, 4.0, 4.0), total_activity_mbq=1.0,
    )
    projection = result.total_outputs["tot_w1"].projection
    bi213_only = result.component_outputs["bi213"]["tot_w1"].projection

Use ``activity_weight`` for branching ratios.

Other beta emitters
~~~~~~~~~~~~~~~~~~~

Most SIMIND isotope files leave out bremsstrahlung. Calculate it from the maximum
energy and betas per decay of each beta branch, and the daughter's atomic number:

.. code-block:: python

    from simind_python_connector import isd_calculator

    p32 = isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16)
    p32.write_isd("p32_brems.isd")

Write the file to the connector's output folder to use it by name.
Pass ``p32.components()`` to ``physics.run_multi_component`` to emit each photon at
the right distance from the decay. For Y-90, the calculated photons are 16–27%
below Lim et al. (2018).
