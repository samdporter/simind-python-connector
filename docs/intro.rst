.. _introduction:

How the connector works
=======================

The connector prepares the input files, runs your separately installed
SIMIND executable and reads its Interfile projections. It can run a single
process or :ref:`use MPI <mpi-execution>`.

1. **Choose a scanner.** Start with a packaged preset or supply your own
   YAML or SMC file. See :doc:`usage`.
2. **Define the source and attenuator.** Supply NumPy arrays or use a
   :doc:`phantom <phantoms>`. Set the :doc:`count scale <normalisation>`
   separately from the number of photon histories.
3. **Choose the acquisition.** Set the detector geometry, views and energy
   windows. To match a measured scan, see :doc:`geometry`.
4. **Read the projections.** Use ``SimindPythonConnector`` for NumPy arrays.
   For STIR, SIRF or PyTorch tensors with PyTomography conventions, compare
   :doc:`backend requirements and array layouts <backends>`.

To try the complete workflow with NumPy, follow :doc:`installation` and
:doc:`tutorial`. For iterative scatter or residual correction, see
:doc:`reconstruction`.
