Density conversion
==================

Compare bilinear and Schneider2000 CT Hounsfield unit (HU) to density
conversions from ``simind_python_connector.converters.attenuation``. Requires
NumPy and Matplotlib; no simulation runs.

Download the script: :download:`plot_06_schneider_density_conversion.py
</examples/getting_started/plot_06_schneider_density_conversion.py>`.

Models compared
---------------

``compare_density_methods`` evaluates three conversions across ``-1050`` to
``2000 HU``:

- ``hu_to_density``: bilinear model through air (``-1000 HU``, ``0.001225 g/cm³``),
  water (``0 HU``, ``1.0 g/cm³``), and cortical bone (``1000 HU``, ``1.85 g/cm³``).
- ``hu_to_density_schneider``: linear interpolation across the HU-midpoint and
  density pairs of the Schneider2000 tissue table.
- ``hu_to_density_schneider_piecewise``: step-function assignment of each
  Schneider2000 tissue segment's constant density across its HU bin.

.. figure:: /_static/examples/density_conversion/density_conversion.png
   :alt: Bilinear and Schneider density curves and their differences
   :width: 100%

   Figure 1. Top: bilinear vs interpolated Schneider curves over the full
   (``-1050`` to ``2000 HU``) and clinical (``-200`` to ``1500 HU``) ranges.
   Bottom: signed differences (interpolated and piecewise minus bilinear).

In lung (``-900`` to ``-500 HU``) and soft tissue, the interpolated Schneider
curve stays within ``~0.02–0.03 g/cm³`` of the bilinear model (while the
stepwise nature of the piecewise model creates sawtooth oscillations up to
``~0.06 g/cm³``). Differences are dominated by bone and metal above ``200 HU``,
where Schneider predicts lower densities—reaching ``-0.37 g/cm³`` at
``1500 HU`` and ``-0.50 g/cm³`` at ``2000 HU``. These curves show model
disagreement, not ground-truth accuracy.
