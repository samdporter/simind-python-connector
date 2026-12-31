STIR, SIRF and PyTomography adaptors
====================================

Check :doc:`backends` for dependencies and array layouts. The snippets below
assume you already have images in your backend. For complete scripts, see
:doc:`example_pages/stir_osem`, :doc:`example_pages/sirf_osem` or
:doc:`example_pages/pytomography_osem`.

All three adaptors share ``set_source``, ``set_mu_map``, ``set_energy_windows``,
``add_config_value``, ``add_runtime_switch``, ``set_activity``, ``set_mpi``,
and component getters:

- ``get_total_output(window=1)`` -> ``tot_w{window}``
- ``get_scatter_output(window=1)`` -> ``sca_w{window}``
- ``get_primary_output(window=1)`` -> ``pri_w{window}``
- ``get_air_output(window=1)`` -> ``air_w{window}``

SCATTWIN returns total projections by default. Set ``CA=2`` before running
to request both primary and scatter. A getter raises ``KeyError`` if the
component is unavailable. See :ref:`component-outputs` for version
differences and derived components.

STIR and SIRF adaptors
----------------------

``StirSimindAdaptor`` and ``SirfSimindAdaptor`` expose the same interface
(returning STIR ``ProjData`` or SIRF ``AcquisitionData``). Both also support:

- ``set_phantom(phantom, *, time_per_projection_s=1.0)`` and
  ``get_ground_truth(image_template)`` as an alternative to ``set_source`` /
  ``set_mu_map``.
- ``set_template(template)`` to configure SIMIND from a backend projection
  object or ``.hs`` header and match the template geometry (see :doc:`geometry`).

.. code-block:: python

    from simind_python_connector import SirfSimindAdaptor, configs
    # For STIR, use StirSimindAdaptor and STIR images and projections.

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
--------------------

``PyTomographySimindAdaptor`` accepts ``(x, y, z)`` ``torch.Tensor`` inputs
and returns tensors ordered as ``(view, bin, axial)``. This example requires
PyTorch and PyTomography. Use the SIMIND ``.h00`` header for
``get_metadata()``. The fallback ``.hs`` header uses a different start angle
(see :doc:`geometry`).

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
