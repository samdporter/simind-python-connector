# simind-python-connector

Run the SIMIND Monte Carlo SPECT simulator from Python 3.10 or newer. Read
projections as NumPy arrays or as native STIR, SIRF, and PyTomography objects.
SIMIND is licensed and installed separately. This project is independent of
SIMIND and Lund University.

## Quick Start

Install the Python package:

```bash
pip install simind-python-connector
```

Download [SIMIND and its manual](https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads) separately. Use the matching `smc_dir` and keep the trailing slash. This example uses the tested Linux V9.1 beta Intel build from 23 December 2026.

```bash
export SIMIND_BIN=/path/to/simind-v9/simind
export SMC_DIR=/path/to/simind-v9/smc_dir/
export SIMIND_VERSION=9
```

Earlier Linux v9 builds could crash or silently corrupt SCATTWIN projections. For v8, change both paths and set `SIMIND_VERSION=8` (the connector default).

Run this script with Python to simulate four views of a small Tc-99m phantom:

```python
import numpy as np
from simind_python_connector import SimindPythonConnector, configs

source = np.zeros((32, 32, 32), dtype=np.float32)  # (z, y, x)
source[12:20, 12:20, 12:20] = 1.0
mu_map = np.zeros_like(source)
mu_map[source > 0] = 0.15  # cm^-1 at 140 keV

connector = SimindPythonConnector(
    configs.get("Example.yaml"), output_dir="output/basic", output_prefix="case01"
)
connector.configure_voxel_phantom(source, mu_map, voxel_size_mm=4.0)
connector.add_config_value(29, 4)  # Number of views
connector.set_energy_windows([126], [154], [0])
connector.add_runtime_switch("FI", "tc99m")
connector.add_runtime_switch("CC", "ma-lehr")
connector.add_runtime_switch("NN", 1)
connector.add_runtime_switch("RR", 42)

outputs = connector.run()
total = outputs["tot_w1"].projection
print(total.shape)  # (4, 32, 32)
```

`tot_w1` is the total projection in the first energy window. Its NumPy axes
are `(view, axial, bin)`, so `total[0]` selects the first detector image.
SIMIND writes its inputs and Interfile outputs under `output/basic/`. This
small run uses the packaged activity settings. See the
[normalisation guide](https://simind-python-connector.readthedocs.io/en/latest/normalisation.html)
to set a known activity or match a reference projection.

See [installation](https://simind-python-connector.readthedocs.io/en/latest/installation.html) for optional dependencies and [Y-90 and Ac-225 examples](https://simind-python-connector.readthedocs.io/en/latest/usage.html#isotope-examples) for other sources.

## Documentation and examples

- [Configure a simulation](https://simind-python-connector.readthedocs.io/en/latest/usage.html) covers phantoms, energy windows, outputs and MPI.
- [Choose a backend](https://simind-python-connector.readthedocs.io/en/latest/backends.html) compares dependencies and array layouts for STIR, SIRF and PyTomography.
- [Browse examples](https://simind-python-connector.readthedocs.io/en/latest/example_pages/index.html) for plotting, DICOM, reconstruction and scatter correction. Examples 11–15 and 17 use shared helpers from a repository checkout.
- [Set up the Y-90 phantom dataset](https://simind-python-connector.readthedocs.io/en/latest/datasets.html) for the measured-data examples. The scan is not redistributed.

## License

Apache 2.0. See [LICENSE](LICENSE).
