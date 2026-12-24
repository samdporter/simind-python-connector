Y-90 post-radioembolisation liver model
=======================================

Model post-radioembolisation Y-90 bremsstrahlung in a synthetic liver with
transported external and local internal bremsstrahlung components.

Run the standalone script with SIMIND available as ``simind`` or through
``SIMIND_BIN``. It needs NumPy, SciPy, Matplotlib and the package's bundled
Y-90 physics data; it does not require a clinical dataset or an imaging backend.

Download the script:
:download:`plot_19_y90_post_radioembolization.py
</examples/real_data/plot_19_y90_post_radioembolization.py>`.

Clinical context: Ahmadzadehfar et al. (2011),
`PubMed 21975832 <https://pubmed.ncbi.nlm.nih.gov/21975832/>`_.

.. figure:: /_static/examples/y90_post_radioembolization/y90_post_radioembolization.png
   :alt: Matched-scale first-view external, internal and combined bremsstrahlung projections
   :width: 100%

   View 1 projections in the 75–225 keV window; external bremsstrahlung uses
   density-aware beta transport, internal bremsstrahlung stays local. Panels
   share a linear scale with the upper 0.5% clipped; displayed arrays use
   Gaussian smoothing at σ = 0.6 pixels.
