Basic simulation
================

Simulate an off-centre hot sphere in a water-filled cylinder and compare two
random seeds. Requires SIMIND, NumPy, and Matplotlib.

Download the script: :download:`plot_01_basic_simulation.py
</examples/getting_started/plot_01_basic_simulation.py>`.

Run ``python plot_01_basic_simulation.py`` from the download directory.

Core workflow
-------------

Each run configures a ``32 x 32 x 32`` voxel phantom (``4.0 mm`` voxels),
four views over 360° (``180.0`` deg start, ``CW``, ``250.0 mm`` radius), and
a Tc-99m ``126–154 keV`` energy window with photon history multiplier
``NN=8`` (8x the quantized histories per voxel):

.. code-block:: python

   connector = SimindPythonConnector(
       configs.get("Example.yaml"), output_dir=output_dir, output_prefix="seed_42"
   )
   connector.configure_voxel_phantom(source=source, mu_map=mu_map, voxel_size_mm=4.0, scoring_routine=1)
   connector.configure_acquisition(geometry)
   connector.set_energy_windows([126.0], [154.0], [0])
   connector.add_runtime_switch("FI", "tc99m")
   connector.add_runtime_switch("CC", "ma-lehr")
   connector.add_runtime_switch("NN", 8)
   connector.add_runtime_switch("RR", 42)
   outputs = connector.run()
   total = outputs["tot_w1"].projection  # shape (view, axial, bin)

Seed comparison & output
------------------------

The script runs twice with ``RR=42`` and ``RR=43`` and prints their
projection sums and mean absolute difference. Differences come solely from
Monte Carlo sampling noise; repeating a seed reproduces the projection array
bit-for-bit.

.. figure:: /_static/examples/basic_simulation/basic_simulation.png
   :alt: Input source, first total projection and a centre-row profile
   :width: 100%

   Figure 1. Central slice of the input source, view 0 of the first run
   (``RR=42``), and its centre-row profile across the hot sphere.
