Dual-isotope cardiac SPECT
==========================

Tc-99m MIBI and I-123 BMIPP in the same heart, each recorded in both energy
windows. The isotopes have separate activity maps and use SIMIND's own ``tc99m``
and ``i123`` files.

Requires SIMIND with ``tc99m.isd`` and ``i123.isd``. Outputs go to
``output/dual_isotope_cardiac/`` by default, or the directory set by
``SIMIND_EXAMPLES_OUTPUT``.

Download the script: :download:`plot_18_dual_isotope_cardiac.py
</examples/real_data/plot_18_dual_isotope_cardiac.py>`.

.. figure:: /_static/examples/dual_isotope_cardiac/dual_isotope_cardiac.png
   :alt: Cardiac source maps and projections of each isotope in two energy windows
   :width: 100%

   I-123 contributes 32% of the counts at 126–154 keV and 99% at 154–184 keV.
