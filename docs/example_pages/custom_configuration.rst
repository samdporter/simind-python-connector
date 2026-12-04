Custom configuration
====================

Edit a bundled ``.smc`` template by parameter name, export it to YAML, reload
it into a fresh configuration, and validate the result. Requires only
``simind-python-connector``; no simulation runs.

Download the script: :download:`plot_04_custom_config.py
</examples/getting_started/plot_04_custom_config.py>`.

Editing, exporting, and validating
----------------------------------

SIMIND stores lengths in **cm** (e.g., ``hole_size_x = 0.111`` cm for
``1.11 mm``, ``collimator_thickness = 2.405`` cm for ``24.05 mm``). The script
updates collimator, resolution, and energy-window parameters via
``set_value``/``set_flag``, writes ``lehr_collimator.yaml`` and
``lehr_high_stats.yaml`` under ``output_dir``, and checks the reloaded config:

.. code-block:: python

   config = SimulationConfig(str(configs.get("input.smc")))
   config.set_value("hole_size_x", 0.111)          # 1.11 mm in cm
   config.set_value("collimator_thickness", 2.405) # 24.05 mm in cm
   config.set_value("energy_resolution", 9.5)      # % at 140 keV
   config.export_yaml(str(output_dir / "lehr_collimator.yaml"))

   reloaded = SimulationConfig(str(configs.get("input.smc")))
   reloaded.import_yaml(str(output_dir / "lehr_collimator.yaml"))
   reloaded.set_value("number_photon_histories", 1e7)
   reloaded.set_flag("write_pulse_height_distribution_to_file", True)
   reloaded.export_yaml(str(output_dir / "lehr_high_stats.yaml"))
   assert reloaded.validate_parameters()
