# simind-python-connector

Run the SIMIND Monte Carlo SPECT simulator from Python and read projections as
NumPy arrays or native STIR, SIRF, and PyTomography objects. Requires Python
3.10 or newer. The licensed SIMIND executable, `smc_dir` and manual are not
included; obtain and install SIMIND separately.

## Quick Start

Install the package (add `[examples]` for plotting dependencies):

```bash
pip install simind-python-connector
```

Download [SIMIND and its manual](https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads) separately. V8 is the supported default; V9 is experimental. Point the connector to the executable and matching `smc_dir` (keep the trailing slash):

```bash
export SIMIND_BIN=/path/to/simind-v8/simind
export SMC_DIR=/path/to/simind-v8/smc_dir/
export SIMIND_VERSION=8
```

Some V9 builds have crashed or produced incorrect SCATTWIN projections. Validate the executable and execution mode with an extended source before quantitative use; see the [validation notes](https://simind-python-connector.readthedocs.io/en/latest/simind_validation.html).

Run a simulation from Python (no STIR, SIRF, or PyTomography required):

```python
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
```

The result is a dictionary of projection components; each value has a NumPy
array shaped `(view, axial, bin)` and paths to its Interfile header and data.
See [installation](https://simind-python-connector.readthedocs.io/en/latest/installation.html), the [usage guide](https://simind-python-connector.readthedocs.io/en/latest/usage.html), and [geometry conventions](https://simind-python-connector.readthedocs.io/en/latest/geometry.html).

## Documentation

- [Workflow tutorial](https://simind-python-connector.readthedocs.io/en/latest/tutorial.html): progressive guide from a basic simulation to reconstruction and Monte Carlo scatter correction.
- [Example gallery](https://simind-python-connector.readthedocs.io/en/latest/example_pages/index.html): downloadable scripts and figures.
- `examples/getting_started/` and `examples/phantoms/`: core simulations, energy windows, custom configs, SCATTWIN vs. PENETRATE, density conversion, and analytic/library phantoms.
- `examples/backends/`: STIR, SIRF, and PyTomography adaptors, plus the [DICOM projection recipe](https://simind-python-connector.readthedocs.io/en/latest/example_pages/dicom_recipe.html).
- `examples/mc_scatter/` and `examples/cil/`: Monte Carlo scatter and residual correction with SIRF OSEM and CIL. The NEMA/IEC examples also require:

  ```bash
  pip install "phantomgen @ git+https://github.com/varzakis/phantomgen"
  ```

- `examples/real_data/`: restricted Y-90 CT conversion and effective attenuation energy, plus synthetic Y-90 post-radioembolization and dual-isotope cardiac SPECT examples. Source data for the measured Y-90 pages are not redistributed; see [datasets](https://simind-python-connector.readthedocs.io/en/latest/datasets.html).
- `examples/cil/plot_16_spectral_unmixing.py`: illustrative Tc-99m/I-123 joint spectral reconstruction with SIRF and CIL; the [gallery page](https://simind-python-connector.readthedocs.io/en/latest/example_pages/spectral_unmixing.html) lists assumptions and run commands.

## License

Apache 2.0. See [LICENSE](LICENSE).
