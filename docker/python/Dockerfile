ARG PYTHON_BASE_IMAGE=python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
FROM ${PYTHON_BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV SIMIND_ROOT=/workspace/simind
ENV SIMIND_BIN=${SIMIND_ROOT}/simind
ENV SIMIND_MPI_BIN=${SIMIND_ROOT}/simind_mpi
ENV SIMIND_SMC_DIR=${SIMIND_ROOT}/smc_dir/
ENV SIMIND_DATA_DIR=${SIMIND_ROOT}/smc_dir/
ENV SMC_DIR=${SIMIND_ROOT}/smc_dir/
ENV SIMIND_PYTHON_CONNECTOR_BLOCK_IMPORTS=sirf,stir,stirextra,pytomography
ENV PYTHONPATH=/workspace/docker/import_guard:${PYTHONPATH}
ENV PATH=${SIMIND_ROOT}/bin:${SIMIND_ROOT}:${PATH}

# MPICH runtime for SIMIND's MPI binary; the compat script exposes the library
# names that binary was built against. See docker/python/install_mpich_compat.sh.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git mpich \
    && rm -rf /var/lib/apt/lists/*

COPY docker/python/install_mpich_compat.sh /usr/local/bin/install_mpich_compat.sh
RUN chmod +x /usr/local/bin/install_mpich_compat.sh \
    && install_mpich_compat.sh

WORKDIR /workspace

COPY . /workspace

RUN python -m pip install --upgrade pip \
    && pip install --constraint /workspace/docker/constraints.txt -e ".[dev,examples]" \
    && pip install "phantomgen @ git+https://github.com/varzakis/phantomgen@d9196118d5caef3f1bd2c27e5732bc03b48aed2a" \
    && python - <<'PY'
import importlib
for module in ("numpy", "matplotlib", "pytest", "phantomgen", "pooch"):
    importlib.import_module(module)
print("Core Python modules available")
PY

CMD ["python", "examples/getting_started/plot_06_schneider_density_conversion.py"]
