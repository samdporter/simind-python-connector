SCATTWIN vs PENETRATE
=====================

Compare SCATTWIN (``scoring_routine=1``, ``CA=2``) and PENETRATE
(``scoring_routine=4``, ``CA=0``, ``Index 53=1``, ``Index 19=-90``) on a hot
sphere in an attenuating cylinder at 140 keV with a 75–225 keV window,
``ma-megp`` collimator, one view and ``NN=120``. The positive photon energy
(Index 1) selects a single energy, so SIMIND does not sample a Y-90 spectrum.
Requires SIMIND, NumPy and Matplotlib.

Download the script: :download:`plot_05_scattwin_vs_penetrate_comparison.py
</examples/getting_started/plot_05_scattwin_vs_penetrate_comparison.py>`.

.. figure:: /_static/examples/scattwin_vs_penetrate/decomposition.png
   :alt: Stacked SCATTWIN primary and scatter bars beside the PENETRATE component breakdown
   :width: 100%

   Figure 1. SCATTWIN primary and scatter totals beside PENETRATE's component
   breakdown.

SCATTWIN's ``pri_w1`` (1.527 counts) bundles every photon that did not scatter
in the phantom—combining geometric primary (``geom_coll_primary``, 0.977 counts /
44.7% of total) with septal penetration, collimator scatter, collimator X-rays
and primary backscatter. PENETRATE isolates ``geom_coll_primary``, so use
PENETRATE ``geom_coll_primary`` (and ``all_interactions - geom_coll_primary``
for scatter plus collimator effects) when normalising against or subtracting
from an analytic projector that models geometric attenuation only; see
:doc:`/normalisation`.
