Dual-isotope cardiac SPECT
==========================

This example compares Tc-99m MIBI perfusion and I-123 BMIPP metabolism in a
shared myocardial phantom. A 10 MBq total activity is split by the maps into
4.95 MBq MIBI and 5.05 MBq BMIPP. Both runs use the same MEGP collimator and
geometry, with both energy windows recorded for each tracer.

.. figure:: /_static/examples/dual_isotope_cardiac/dual_isotope_cardiac.png
   :alt: Cardiac source maps and matched projections in two energy windows
   :width: 100%

   Left, relative source activity. The four detector images show the first
   view on a shared count scale. Across six views, I-123 accounted for 31–32%
   of counts at 126–154 keV and 99% at 154–184 keV (SIMIND V8 and V9.1 beta).

Photon energies come from SIMIND's ``tc99m`` and ``i123`` files. The example
illustrates cross-talk and perfusion/metabolism mismatch, not clinical camera performance.
See `Ko et al. <https://pubmed.ncbi.nlm.nih.gov/25217037/>`_ for clinical
dual-isotope imaging with these tracers.

Download the script:
:download:`plot_18_dual_isotope_cardiac.py <../examples/real_data/plot_18_dual_isotope_cardiac.py>`.
