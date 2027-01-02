.. _usage:

Usage Guide
===========

Quick Start
-----------

Use ``SimindPythonConnector`` for direct Python control of SIMIND without any
reconstruction-package dependency. Follow :doc:`installation` to match the binary,
``smc_dir`` and ``SIMIND_VERSION`` before running the examples.

.. code-block:: python

    import numpy as np
    from simind_python_connector import SimindPythonConnector, configs

    source = np.zeros((32, 32, 32), dtype=np.float32)  # (z, y, x)
    source[12:20, 12:20, 12:20] = 1.0
    mu_map = np.zeros_like(source)
    mu_map[source > 0] = 0.15  # cm^-1 at photon energy

    connector = SimindPythonConnector(configs.get("Example.yaml"), "output/basic", "case01")
    connector.configure_voxel_phantom(source, mu_map, voxel_size_mm=4.0)
    connector.set_energy_windows([126], [154], [0])
    connector.add_runtime_switch("FI", "tc99m")
    connector.add_runtime_switch("CC", "ma-lehr")
    connector.add_runtime_switch("NN", 1)
    connector.add_runtime_switch("RR", 42)

    outputs = connector.run()
    print(outputs["tot_w1"].projection.shape)

Keep the ``RR`` seed small (below about 100): SIMIND run time grows with its
value.

V8 is the supported default. V9 is experimental; some builds have aborted or
produced incorrect projections, including SCATTWIN. Validate your exact build
and execution mode with an extended source before quantitative use; see
:doc:`simind_validation`.

``configs.list()`` lists the bundled scanner presets (``Example.yaml``,
``AnyScan.yaml``, ``Discovery670.yaml``, ``MLD001_SCAN0.yaml``, and
``input.smc``); pass any of them to ``configs.get(name)``, or pass a path to
your own ``.yaml`` or ``.smc`` file.

``connector.run()`` returns ``dict[str, ProjectionResult]`` keyed by output
component (e.g. ``"tot_w1"``, ``"sca_w1"``, ``"pri_w1"``). Each
``ProjectionResult`` provides:

- ``.projection``: NumPy array with shape ``(view, axial, bin)``
- ``.header_path``: ``Path`` to the converted ``.hs`` Interfile header
- ``.data_path``: ``Path`` to the binary projection file
- ``.metadata``: ``dict[str, str]`` parsed from the header (includes
  ``"derived"`` when an order-0 component was computed as ``tot - sca`` or
  ``tot - pri``)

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
``configure_simind_spectrum`` accepts a SIMIND isotope name, a path to a
``.isd`` file, or an ``EmissionSpectrum`` (plus optional ``scatter_orders``);
an external ``.isd`` file is staged in the connector's output folder under its
base name, and a trailing ``.isd`` is removed from an isotope name. With
``PENETRATE`` it sets Indexes 20 and 21 for a single window and clears any
connector-managed SCATTWIN window file. With ``DUMMY`` it sets Index 20 to the
highest upper bound and Index 21 to the lowest lower bound.

STIR and SIRF use a constructor scoring-routine override for voxel and
source/mu-map inputs, but use Index 84 from the configuration for analytic and
library phantoms. If an override and Index 84 differ before the phantom type is
known, mode-specific window checks and settings are deferred until
``set_phantom`` or ``run`` resolves the effective routine. Reconfigure this
function after changing the active routine.

For a joint two-isotope, multi-window reconstruction example, see
:doc:`example_pages/spectral_unmixing`. It demonstrates response calibration and
fixed or refreshed additive scatter with SIRF/CIL operators. Its documented
monoenergetic pilot assumptions are part of that example.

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

Phantoms, Geometry, and Activity
--------------------------------

Voxel phantoms
~~~~~~~~~~~~~~

``configure_voxel_phantom(source, mu_map, voxel_size_mm=4.0, scoring_routine=None, mu_map_type="attenuation", mu_map_energy_kev=None)``
writes ``{output_prefix}_src.smi`` and ``{output_prefix}_dns.dmi``:

- ``source`` and ``mu_map`` must be matching 3D ``(z, y, x)`` arrays (not a
  ``1x1x1`` volume).
- ``voxel_size_mm`` accepts a scalar or ``(z, y, x)`` with equal ``y`` and
  ``x`` dimensions (SIMIND requires square in-plane pixels).
- ``mu_map_type`` selects how ``mu_map`` is interpreted: ``"attenuation"``
  (:math:`\mathrm{cm}^{-1}` at ``mu_map_energy_kev``, defaulting to
  ``abs(Index 1)``), ``"density"`` (:math:`\mathrm{g/cm}^3`), or ``"hu"`` (CT
  Hounsfield units converted via ``hu_to_density_schneider``).
- ``quantization_scale`` (on the constructor, in ``(0, 1]``) controls integer
  quantisation of ``source`` up to ``32767 * quantization_scale``. A non-zero
  source that rounds to all zeros raises ``ValueError``.

V9 centring offsets and the default-orientation requirement apply to these
connector-managed maps; see :doc:`geometry`. To avoid the oblique-photon
azimuth issue described there, use ``run(rotate_views=True)``, here or on the
STIR and SIRF adaptors. It rotates maps and starts SIMIND once per view; it
requires the phantom to fit inside the maps' inscribed cylinder and does not
support MPI, orbit files, or switches that move or replace the maps. Rotation
interpolates density and quantizes source weights, so inspect geometry and
count behavior for your case. See :doc:`geometry` for boundary and runtime
details.

Analytic, library, and typed voxel phantoms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``configure_phantom(phantom, *, time_per_projection_s=1.0, scoring_routine=None)``
accepts ``AnalyticPhantom``, ``LibraryPhantom``, or ``VoxelPhantom`` objects
from ``simind_python_connector.phantoms`` (see :doc:`phantoms`). For a
``VoxelPhantom``, ``time_per_projection_s`` sets Index 25 from
``sum(activity_mbq) * time_per_projection_s``. The most recent
``configure_phantom`` or ``configure_voxel_phantom`` call wins.

Acquisition geometry and config indices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``add_config_value(index, value)`` to set individual SIMIND parameter
indices directly (for example, ``connector.add_config_value(29, 60)`` for 60
projections), or ``configure_acquisition(geometry)`` to apply a full
``ProjectionGeometry``:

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

Known-activity scaling
~~~~~~~~~~~~~~~~~~~~~~

``set_activity(activity_mbq, time_per_projection_s=1.0)`` sets SIMIND Index 25
(``MBq * s`` per projection) so projections come out on that count scale. It
does not change the number of simulated photon histories; see
:doc:`normalisation`.

Energy windows and scoring routines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Interfile connector supports scoring routines ``DUMMY`` (0), ``SCATTWIN``
(1), and ``PENETRATE`` (4) in Index 84; ``LIST_MODE`` (2) and
``FORCED_COLLIMATION`` (3) are rejected because their outputs are not Interfile
projections.

``set_energy_windows(lower_bounds, upper_bounds, scatter_orders)`` writes a
SCATTWIN window file (``{output_prefix}.win``) used automatically unless an
explicit ``FW`` switch is set. ``DUMMY`` and ``PENETRATE`` use one window that
spans all windows requested; DUMMY stores those bounds in Indexes 20 and 21,
while PENETRATE requires exactly one window and clears the managed SCATTWIN
file.

Runtime Control
---------------

- ``output_prefix`` must match ``[a-z0-9][a-z0-9_]*`` (no ``-`` or ``.``) and
  be at most 47 characters so SIMIND does not split arguments or truncate output
  extensions.
- ``NN`` must be an integer ``>= 1`` (otherwise SIMIND truncates the run).
- Leave Index 83 at zero to control scatter order, including primary-only
  runs (``SC=0``). An energy cutoff sets the maximum scatter order to 10
  (SIMIND v9 manual, pp. 21–22).
- ``CA`` selects SCATTWIN output files. ``0`` writes ``tot`` only by default.
  In tested V8 builds, ``1`` writes ``air``, ``tot``, ``sca`` and ``2`` also writes
  ``pri``. In tested V9 builds, ``1`` writes ``air`` and ``tot`` and ``2`` also writes
  ``pri``, ``sca`` and ``ai2``. For order-0 windows the connector derives a missing
  component from ``tot_wN - sca_wN`` or ``tot_wN - pri_wN`` when possible.
  See the SIMIND v9 manual, p. 66, and :ref:`simind-version-compatibility`.
- ``RuntimeOperator`` passes per-run switch overrides and an optional
  ``orbit_file`` (which must be an existing regular file):

.. code-block:: python

    from simind_python_connector import RuntimeOperator

    outputs = connector.run(
        RuntimeOperator(switches={"NN": 4, "RR": 42})
    )

Invalid inputs raise ``ValueError`` or ``FileNotFoundError`` before managed
files are written or previous outputs are cleared; SIMIND execution errors raise
``SimulationError``.

MPI Execution
-------------

``set_mpi(processes, split_projections=False)`` runs SIMIND under ``mpirun``
using ``simind_mpi`` (resolved from ``SIMIND_MPI_BIN``, next to
``SIMIND_BIN``, or on ``PATH``; pass ``None`` to disable MPI). ``processes``
must be a Python or NumPy integer ``>= 1`` (never ``bool``, floats, or
strings).

- **Replicate mode (default, ``split_projections=False``):** every process
  simulates all projections and SIMIND sums the results. When ``RR`` is omitted,
  ``simind_mpi`` seeds rank ``r`` (from 0) as ``RR = r + 1``; a fixed ``RR`` is
  rejected for ``processes > 1`` because every rank would repeat identical
  histories.
- **Split-projection mode (``split_projections=True``, ``/MP``):** projections
  are divided across ranks. Index 29 (number of projections) must be a multiple
  of ``processes``, a fixed ``RR`` is allowed, and ``PENETRATE`` is rejected
  because ``simind_mpi`` writes only the primary rank's PENETRATE projections.

.. code-block:: python

    connector.set_mpi(4)

Adaptor Workflows
-----------------

Use an adaptor when you want native objects for STIR, SIRF, or PyTomography.
All three adaptors share ``set_source``, ``set_mu_map``, ``set_energy_windows``,
``add_config_value``, ``add_runtime_switch``, ``set_activity``, ``set_mpi``,
and component getters:

- ``get_total_output(window=1)`` -> ``tot_w{window}``
- ``get_scatter_output(window=1)`` -> ``sca_w{window}``
- ``get_primary_output(window=1)`` -> ``pri_w{window}``
- ``get_air_output(window=1)`` -> ``air_w{window}``

Set ``CA=2`` before running SCATTWIN to use both component getters on v8 and v9.

STIR and SIRF adaptors
~~~~~~~~~~~~~~~~~~~~~~

``StirSimindAdaptor`` and ``SirfSimindAdaptor`` expose the same interface
(returning STIR ``ProjData`` or SIRF ``AcquisitionData``). Both also support:

- ``set_phantom(phantom, *, time_per_projection_s=1.0)`` and
  ``get_ground_truth(image_template)`` as an alternative to ``set_source`` /
  ``set_mu_map``.
- ``set_template(template)`` to configure SIMIND from a backend projection
  object or ``.hs`` header and return outputs in that exact geometry.

.. code-block:: python

    from simind_python_connector import SirfSimindAdaptor, configs
    # Swap SirfSimindAdaptor -> StirSimindAdaptor for STIR objects

    adaptor = SirfSimindAdaptor(
        config_source=configs.get("Example.yaml"),
        output_dir="output/sirf_adaptor",
        output_prefix="sirf_case01",
    )
    adaptor.set_source(sirf_source)
    adaptor.set_mu_map(sirf_mu_map)
    adaptor.set_template(template_proj)
    adaptor.set_energy_windows([75], [225], [0])
    adaptor.add_runtime_switch("FI", "y90_tissue")
    adaptor.add_runtime_switch("CC", "ma-megp")
    adaptor.add_runtime_switch("CA", 2)
    adaptor.add_runtime_switch("RR", 42)

    adaptor.run()
    primary = adaptor.get_primary_output(window=1)
    scatter = adaptor.get_scatter_output(window=1)

PyTomography adaptor
~~~~~~~~~~~~~~~~~~~~

``PyTomographySimindAdaptor`` accepts ``(x, y, z)`` ``torch.Tensor`` inputs,
returns ``(view, bin, axial)`` ``torch.Tensor`` outputs, and exposes
``get_output_header_path(key)`` (in SIMIND's start-angle convention) for
``pytomography.io.SPECT.simind.get_metadata``:

.. code-block:: python

    import torch
    from pytomography.io.SPECT import simind as pytomo_simind
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from simind_python_connector import PyTomographySimindAdaptor, configs

    adaptor = PyTomographySimindAdaptor(
        config_source=configs.get("Example.yaml"),
        output_dir="output/pytomo_adaptor",
        output_prefix="pytomo_case01",
    )
    adaptor.set_source(source_tensor_xyz)
    adaptor.set_mu_map(mu_tensor_xyz)
    adaptor.set_energy_windows([75], [225], [0])
    adaptor.add_runtime_switch("FI", "y90_tissue")
    adaptor.add_runtime_switch("CC", "ma-megp")
    adaptor.add_runtime_switch("CA", 2)
    adaptor.add_runtime_switch("RR", 42)
    adaptor.run()

    projections = adaptor.get_total_output(window=1).to(dtype=torch.float32)
    header = adaptor.get_output_header_path("tot_w1")
    object_meta, proj_meta = pytomo_simind.get_metadata(str(header))

    system_matrix = SPECTSystemMatrix(
        obj2obj_transforms=[],
        proj2proj_transforms=[],
        object_meta=object_meta,
        proj_meta=proj_meta,
    )

Density Conversion
------------------

Convert CT Hounsfield units directly with ``hu_to_density_schneider`` (or pass
``mu_map_type="hu"`` to ``configure_voxel_phantom``):

.. code-block:: python

    import numpy as np
    from simind_python_connector.converters.attenuation import hu_to_density_schneider

    hu_image = np.array([[-1000, 0, 500], [800, 1200, 2000]])
    density_map = hu_to_density_schneider(hu_image)
