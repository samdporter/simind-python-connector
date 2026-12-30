# Docker environments

`docker/compose.yaml` defines four development and example environments:

- `python`: core Python workflows; blocks SIRF, STIR, and PyTomography imports.
- `stir` and `sirf`: backend-specific workflows based on `synerbi/sirf`.
- `pytomography`: PyTomography workflows.

Each service installs this repository and enables an import guard for the
selected backend.

## Build and run

Build an image and open its default command:

```bash
docker compose -f docker/compose.yaml build stir
docker compose -f docker/compose.yaml run --rm stir
```

Run a backend adaptor example:

```bash
docker compose -f docker/compose.yaml run --rm stir python examples/backends/plot_07a_stir_adaptor_osem.py
docker compose -f docker/compose.yaml run --rm sirf python examples/backends/plot_07b_sirf_adaptor_osem.py
docker compose -f docker/compose.yaml run --rm pytomography python examples/backends/plot_07c_pytomography_adaptor_osem.py
```

Run the container checks or selected example groups:

```bash
bash scripts/run_container_validation.sh
bash scripts/run_container_examples.sh --only-core
bash scripts/run_container_examples.sh --only-pytomography
bash scripts/run_container_examples.sh --only-osem
```

## SIMIND and platform

The supplied package and images do not include the licensed SIMIND executable,
`smc_dir`, or manual. Obtain and install SIMIND separately from the [official
SIMIND downloads page](https://www.msf.lu.se/en/research/simind-monte-carlo-program/downloads).
The repository's `.dockerignore` excludes `./simind` from image builds. For
Compose runs, place the executable, its matching `smc_dir`, and manual under
host `./simind`; the repository bind mount makes them available at
`/workspace/simind`. For another build setup, keep them outside the Docker
build context or provide them at runtime.

The runners use `./simind/simind` when present and skip SIMIND-dependent checks
otherwise. Add `--require-simind` to fail when it is missing. For example:

```bash
bash scripts/run_container_validation.sh --with-simind --require-simind
```

``--require-simind`` checks for SIMIND when SIMIND-dependent checks are
selected. This validation command also expects the matching ``simind_mpi``
beside ``simind`` for its MPI checks.

The runners detect the SIMIND binary architecture and choose a Docker platform
when needed. Override it with `--docker-platform`, for example:

```bash
bash scripts/run_container_examples.sh --only-core --docker-platform linux/amd64
```

All images include MPICH. The SIRF and STIR images select MPICH's `mpirun` so
`set_mpi(n)` can use an MPICH-built `simind_mpi`.

## Base images

Compose pins the default SIRF/STIR, Python, and PyTomography base images by
immutable Docker Hub OCI index digest. To use another base image, override the
service's build argument (`SIRF_BASE_IMAGE`, `STIR_BASE_IMAGE`,
`PYTHON_BASE_IMAGE`, or `PYTOMO_BASE_IMAGE`):

```bash
docker compose -f docker/compose.yaml build --build-arg SIRF_BASE_IMAGE=synerbi/sirf:VERSION sirf
```

The `python` image includes the packaged `input.smc`; the adaptor examples use
the reduced `Example.yaml` configuration.
