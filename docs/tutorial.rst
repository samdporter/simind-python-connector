.. _tutorial:

Run your first simulation
=========================

Follow :doc:`installation` to install the Python package and configure SIMIND. The first simulation uses NumPy and the SIMIND executable.

Simulate four Tc-99m views
--------------------------

Save this code as ``first_simulation.py`` and run
``python first_simulation.py``. It simulates a small Tc-99m source in a
``126–154 keV`` window and writes the input and output files to
``output/basic/`` relative to your working directory.

.. literalinclude:: ../README.md
   :language: python
   :start-after: ```python
   :end-before: ```

The printed shape is ``(4, 32, 32)``, ordered as ``(view, axial, bin)``.
``tot_w1`` is the total projection in the first energy window. Use
``total[0]`` to select the first detector image. Source values control the
number of photon histories. See :doc:`normalisation` to set a known activity
or scale to a reference projection.

Install the ``[examples]`` extra to run and plot the
:doc:`example_pages/basic_simulation` and :doc:`example_pages/multi_window`
scripts. They write to ``output/`` by default. Set ``SIMIND_EXAMPLES_OUTPUT``
to choose another location.

Next steps
----------

- :doc:`Change the scanner, energy windows or MPI settings <usage>`.
- :doc:`Build a phantom <phantoms>` or :doc:`convert CT values to density
  <example_pages/density_conversion>`.
- :doc:`Choose a reconstruction backend <backends>` or
  :doc:`load measured DICOM projections <example_pages/dicom_recipe>`.
- :doc:`Apply scatter or residual corrections <reconstruction>` with the
  :ref:`shared NEMA/IEC simulation <shared-nema>`.
- :doc:`Set up the measured Y-90 phantom data <datasets>`.
