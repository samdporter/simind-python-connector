Multi-window simulation
=======================

Simulate three Lu-177 energy windows around the ``208 keV`` photopeak in one
run and apply triple-energy-window (TEW) scatter correction. Requires SIMIND,
NumPy, and Matplotlib.

Download the script: :download:`plot_03_multi_window.py
</examples/getting_started/plot_03_multi_window.py>`.

Energy windows & TEW scaling
----------------------------

The run configures four views (``NN=10``, ``FI="lu177"``, ``CC="ma-megp"``),
sets photon direction via ``add_config_value(19, 2)``, and defines three
contiguous windows with ``set_energy_windows``:

- Lower scatter (``tot_w1``): ``166–187 keV`` (width ``21 keV``)
- Photopeak (``tot_w2``): ``187–229 keV`` (width ``42 keV``)
- Upper scatter (``tot_w3``): ``229–250 keV`` (width ``21 keV``)

``tew_correction(...)`` scales each side window to the photopeak width and
takes half their sum—assuming a linear scatter spectrum across the three
windows—before subtracting from the photopeak and clipping negative bins to
zero:

.. math::

   S_{\text{TEW}} = \frac{W_{\text{peak}}}{2 W_{\text{lower}}} C_{\text{lower}}
                  + \frac{W_{\text{peak}}}{2 W_{\text{upper}}} C_{\text{upper}}

.. figure:: /_static/examples/multi_window/multi_window.png
   :alt: Source and five TEW panels from the lower window to the corrected image
   :width: 100%

   Figure 1. Input source, three energy-window projections, TEW scatter
   estimate, and clipped corrected projection. Lower scatter, upper scatter,
   and TEW scatter share one colour scale; photopeak and TEW-corrected share
   another.

With Lu-177 at ``208 keV``, the lower window captures substantial down-scatter
while the upper window is nearly empty. Subtracting the estimate reduces
background in the photopeak image; the script also prints the fraction of
counts and pixels clipped at zero.
