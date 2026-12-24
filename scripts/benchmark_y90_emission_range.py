"""Check Y-90 radial emission transport against the published fastY90 bound."""

from __future__ import annotations

import numpy as np

from simind_python_connector import physics, y90


REFERENCE_RADIUS_MM = 6.0
GRID_SIZE = 61


def main() -> None:
    table = y90.y90_table()
    radial_cdf = table.eb_range_cdf
    radius_mm = radial_cdf.r_water_cm * 10.0
    table_fraction = float(np.interp(REFERENCE_RADIUS_MM, radius_mm, radial_cdf.cdf))

    # Exercise the same CDF through the package's isotropic WEPL transport on
    # a 1 mm water grid. This also exposes voxel-grid discretization effects.
    source = np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float64)
    center = GRID_SIZE // 2
    source[center, center, center] = 1.0
    water = np.ones_like(source)
    transported, _ = physics.apply_isotropic_wepl_transport(
        source,
        water,
        (1.0, 1.0, 1.0),
        radial_cdf,
        num_directions=32,
    )
    z, y, x = np.indices(transported.shape)
    radius_from_source_mm = np.sqrt(
        (z - center) ** 2 + (y - center) ** 2 + (x - center) ** 2
    )
    grid_fraction = float(
        transported[radius_from_source_mm <= REFERENCE_RADIUS_MM].sum()
        / transported.sum()
    )

    print(f"packaged EB CDF at {REFERENCE_RADIUS_MM:.1f} mm: {table_fraction:.4%}")
    print(
        f"1 mm-grid transported fraction at {REFERENCE_RADIUS_MM:.1f} mm: "
        f"{grid_fraction:.4%}"
    )
    print("GATE fastY90 guide: >95% of bremsstrahlung generated within 6 mm")


if __name__ == "__main__":
    main()
