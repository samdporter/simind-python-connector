"""Joint Tc-99m/I-123 spectral unmixing with fixed and refreshed scatter.

Run from the repository root with ``python -m examples.cil.plot_16_spectral_unmixing
--smoke``. The smoke run uses six views and one scatter refresh. The full mode
uses 60 views and saves each requested seed in its own output directory.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples._spectral import (
    SpectralPhantom,
    configure_spectral_windows,
    discrete_line,
    fit_spectral_response,
    parent_component_sums,
    rods_phantom,
    spheres_phantom,
    tew_comparator,
    tew_window_widths,
    validate_response_holdout,
)
from examples._spectral_evaluation import (
    activity_metrics,
    cached_simulation,
    make_run_dir,
    save_configuration,
    save_metrics,
    scatter_refresh_seed,
    simind_to_sirf_projection,
    sirf_to_simind_projection,
    validate_reconstruction,
)


def _simulate(
    run_dir: Path,
    name: str,
    source: np.ndarray,
    density: np.ndarray,
    spectrum: Any,
    *,
    views: int,
    seed: int,
    quantization_scale: float,
    window_bounds: tuple[tuple[float, float], ...] | None = None,
    cache: dict[str, Any] | None = None,
    cache_key: str | None = None,
) -> dict[str, np.ndarray]:
    if cache is not None and cache_key is not None:
        return cached_simulation(
            cache,
            cache_key,
            lambda: _simulate(
                run_dir,
                name,
                source,
                density,
                spectrum,
                views=views,
                seed=seed,
                quantization_scale=quantization_scale,
                window_bounds=window_bounds,
                cache=None,
            ),
        )
    from simind_python_connector import RuntimeOperator, SimindPythonConnector, configs
    from simind_python_connector.utils.interfile import ProjectionGeometry

    connector = SimindPythonConnector(
        configs.get("Discovery670.yaml"),
        str(run_dir / name),
        name,
        simind_version=8,
        quantization_scale=quantization_scale,
    )
    connector.configure_voxel_phantom(
        source,
        density,
        voxel_size_mm=(4.0, 4.0, 4.0),
        mu_map_type="density",
    )
    connector.configure_acquisition(
        ProjectionGeometry(
            num_projections=views,
            extent_deg=360.0,
            direction="CW",
            start_angle_deg=180.0,
            radius_mm=200.0,
            radii_mm=None,
            num_bins=48,
            num_axial=48,
            bin_size_mm=4.0,
            axial_size_mm=4.0,
            image_duration_s=views * 10.0,
        )
    )
    connector.add_config_value(83, 0)
    connector.add_config_value(84, 1)
    connector.add_runtime_switch("NN", 1)
    connector.add_runtime_switch("CA", 2)
    connector.add_runtime_switch("RR", seed)
    connector.set_activity(float(np.sum(source)), 10.0)
    configure_spectral_windows(
        connector,
        spectrum,
        window_bounds or ((119.4, 151.1), (151.1, 182.9)),
        collimator="ma-lehr",
    )
    orbit_path = run_dir / f"{name}_fixed.cor"
    orbit_path.write_text(
        "".join(f"{20.0:12.3f}{24:6d}\n" for _ in range(views)), encoding="ascii"
    )
    outputs = connector.run(RuntimeOperator(orbit_file=orbit_path))
    from simind_python_connector.utils.interfile import (
        InterfileHeader,
        read_projection_geometry,
    )

    actual_geometry = read_projection_geometry(
        InterfileHeader.from_file(outputs["tot_w1"].header_path)
    )
    actual_radii = actual_geometry.radii_mm or (actual_geometry.radius_mm,) * views
    if actual_geometry.num_projections != views or any(
        radius is None or abs(float(radius) - 200.0) > 1.0 for radius in actual_radii
    ):
        raise RuntimeError(
            "SIMIND output geometry does not match the requested 200 mm orbit: "
            f"views={actual_geometry.num_projections}, radii={actual_radii}"
        )
    return {
        key: np.asarray(value.projection, dtype=np.float64)
        for key, value in outputs.items()
        if key.startswith(("tot_w", "sca_w", "pri_w"))
    }


def _sirf_operators(
    run_dir: Path,
    template: Any,
    attenuation_by_isotope: list[np.ndarray],
    image_shape: tuple[int, ...],
):
    """Build matching energy-specific SIRF models and ndarray adapters."""
    import sirf.STIR as sirf

    from simind_python_connector.builders import STIRSPECTImageDataBuilder
    from simind_python_connector.recon.projector import spectub_attenuation_array

    run_dir.mkdir(parents=True, exist_ok=True)

    image_builder = STIRSPECTImageDataBuilder(
        {
            "!matrix size [1]": str(image_shape[2]),
            "!matrix size [2]": str(image_shape[1]),
            "!matrix size [3]": str(image_shape[0]),
            "scaling factor (mm/pixel) [1]": "4",
            "scaling factor (mm/pixel) [2]": "4",
            "scaling factor (mm/pixel) [3]": "4",
        },
        backend="sirf",
    )
    image_builder.set_pixel_array(np.zeros(image_shape, dtype=np.float32))
    prototype = image_builder.build(output_path=run_dir / "image_template")
    models = []
    forward = []
    adjoint = []
    for isotope, attenuation in enumerate(attenuation_by_isotope):
        attenuation_builder = STIRSPECTImageDataBuilder(
            {
                "!matrix size [1]": str(image_shape[2]),
                "!matrix size [2]": str(image_shape[1]),
                "!matrix size [3]": str(image_shape[0]),
                "scaling factor (mm/pixel) [1]": "4",
                "scaling factor (mm/pixel) [2]": "4",
                "scaling factor (mm/pixel) [3]": "4",
            },
            backend="sirf",
        )
        attenuation_builder.set_pixel_array(
            spectub_attenuation_array(attenuation).astype(np.float32)
        )
        mu_image = attenuation_builder.build(
            output_path=run_dir / f"attenuation_{isotope}"
        )
        matrix = sirf.SPECTUBMatrix()
        matrix.set_attenuation_image(mu_image)
        # This pilot omits an energy-specific collimator PSF. The fixed 20 cm
        # orbit and attenuation remain in the model; resolution is a stated
        # deviation from the intended Discovery 670 response chain.
        matrix.set_resolution_model(0.0, 0.0, False)
        model = sirf.AcquisitionModelUsingMatrix(matrix)
        model.set_up(template, prototype)
        models.append(model)

        def as_image(array: np.ndarray):
            image = prototype.clone()
            image.fill(np.asarray(array, dtype=np.float32))
            return image

        def make_forward(acq_model):
            def apply(array):
                result = np.asarray(
                    acq_model.direct(as_image(array)).as_array(), dtype=float
                )
                if result.ndim == 4 and result.shape[0] == 1:
                    return sirf_to_simind_projection(result)
                return result

            return apply

        def make_adjoint(acq_model):
            def apply(array):
                data = template.clone()
                values = np.asarray(array, dtype=np.float32)
                if len(data.dimensions()) == values.ndim + 1:
                    values = simind_to_sirf_projection(values)
                data.fill(values)
                return np.asarray(acq_model.adjoint(data).as_array(), dtype=float)

            return apply

        forward.append(make_forward(model))
        adjoint.append(make_adjoint(model))
    return prototype, forward, adjoint, models


def _run_one(
    *,
    phantom_name: str,
    scatter: str,
    seed: int,
    replicate_index: int,
    smoke: bool,
    root: Path,
    dataset_cache: dict[str, Any],
) -> Path:
    import sirf.STIR as sirf

    from simind_python_connector.builders import STIRSPECTAcquisitionDataBuilder
    from simind_python_connector.recon.spectral import (
        em_reconstruct,
        iterative_scatter_em,
    )
    from simind_python_connector.recon.spectral_cil import SpectralAcquisitionModel

    phantom: SpectralPhantom = (
        rods_phantom(water=True)
        if phantom_name == "rods"
        else spheres_phantom(water=True)
    )
    views = 6 if smoke else 60
    iterations = 6 if smoke else 20
    quantization_scale = 0.003 if smoke else 0.03
    run_dir = make_run_dir(root, phantom=phantom_name, scatter=scatter, seed=seed)
    cache_provenance = dataset_cache.setdefault(
        "__provenance__", {"origin_seed": seed, "origin_run_dir": str(run_dir)}
    )
    started = time.perf_counter()
    response_lines = (
        discrete_line("tc99m_line", 140.5),
        discrete_line("i123_line", 159.0),
    )

    template = STIRSPECTAcquisitionDataBuilder(
        header_overrides={
            "!matrix size [1]": "48",
            "!matrix size [2]": "48",
            "!number of projections": str(views),
            "scaling factor (mm/pixel) [1]": "4",
            "scaling factor (mm/pixel) [2]": "4",
            "!direction of rotation": "CW",
            "start angle": "180",
            "Radius": "200",
        },
        backend="sirf",
    ).build(output_path=run_dir / "projection_template")
    sirf.AcquisitionData.set_storage_scheme("memory")

    measured_parts = []
    primary_parts = []
    scatter_parts = []
    parent_outputs = {}
    calibration_counts = np.zeros((2, 2), dtype=float)
    calibration_sources = []
    z, y, x = np.indices(phantom.tc_mbq_zyx.shape)
    for isotope, centre in enumerate(((15, 16, 16), (32, 31, 31))):
        cz, cy, cx = centre
        mask = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 3**2
        calibration = np.zeros_like(phantom.tc_mbq_zyx)
        calibration[mask] = 4.0 / mask.sum()
        calibration_sources.append(calibration)
        outputs = _simulate(
            run_dir,
            f"calibration_{isotope}",
            calibration,
            np.zeros_like(phantom.density_g_cm3_zyx),
            response_lines[isotope],
            views=views,
            seed=seed + 20 + isotope,
            quantization_scale=quantization_scale,
            cache=dataset_cache,
            cache_key=f"{phantom_name}:{views}:{quantization_scale}:calibration:{isotope}",
        )
        parent_outputs["tc99m" if isotope == 0 else "i123"] = outputs
        calibration_counts[:, isotope] = np.array(
            [outputs[f"pri_w{k}"].sum() for k in (1, 2)]
        )

    for isotope, (source, spectrum) in enumerate(
        (
            (phantom.tc_mbq_zyx, response_lines[0]),
            (phantom.i_mbq_zyx, response_lines[1]),
        )
    ):
        outputs = _simulate(
            run_dir,
            f"parent_{isotope}",
            source,
            phantom.density_g_cm3_zyx,
            spectrum,
            views=views,
            seed=seed + isotope,
            quantization_scale=quantization_scale,
            cache=dataset_cache,
            cache_key=f"{phantom_name}:{views}:{quantization_scale}:parent:{isotope}",
        )
        parent_outputs["tc99m" if isotope == 0 else "i123"] = outputs
        totals = np.stack([outputs[f"tot_w{k}"] for k in (1, 2)])
        primaries = np.stack([outputs[f"pri_w{k}"] for k in (1, 2)])
        scatters = np.stack(
            [outputs.get(f"sca_w{k}", np.zeros_like(totals[k - 1])) for k in (1, 2)]
        )
        measured_parts.append(totals)
        primary_parts.append(primaries)
        scatter_parts.append(scatters)

    measured_expectation = np.sum(measured_parts, axis=0)
    counts = np.random.default_rng(seed).poisson(np.maximum(measured_expectation, 0.0))
    known_scatter = np.sum(scatter_parts, axis=0)
    # Build one acquisition model and use its views for every spectral window.
    from simind_python_connector.converters.attenuation import density_to_attenuation

    calibration_dir = run_dir / "calibration_models"
    calibration_dir.mkdir()
    _, calibration_forward, _, _ = _sirf_operators(
        calibration_dir,
        template,
        [np.zeros_like(phantom.density_g_cm3_zyx)] * 2,
        phantom.tc_mbq_zyx.shape,
    )
    reconstruction_dir = run_dir / "reconstruction_models"
    reconstruction_dir.mkdir()
    attenuation_maps = [
        density_to_attenuation(phantom.density_g_cm3_zyx, energy)
        for energy in (140.5, 159.0)
    ]
    prototype, forward, adjoint, models = _sirf_operators(
        reconstruction_dir, template, attenuation_maps, phantom.tc_mbq_zyx.shape
    )
    calibration_projection_sums = np.zeros(2, dtype=float)
    for isotope, calibration in enumerate(calibration_sources):
        unit_projection = np.asarray(
            calibration_forward[isotope](calibration), dtype=float
        )
        calibration_projection_sums[isotope] = float(unit_projection.sum())
        if (
            not np.isfinite(calibration_projection_sums[isotope])
            or calibration_projection_sums[isotope] <= 0
        ):
            raise RuntimeError("calibration forward model has no positive sensitivity")
    calibration = fit_spectral_response(
        calibration_counts,
        calibration_projection_sums,
        window_labels=("119.4_151.1_keV", "151.1_182.9_keV"),
        isotope_labels=("tc99m", "i123"),
        calibration_metadata={
            "window_bounds_kev": [[119.4, 151.1], [151.1, 182.9]],
            "exposure_s": 10.0,
            "activity_units": "MBq",
            "count_units": "counts",
            "camera": "Discovery670",
            "collimator": "ma-lehr",
            "geometry": {"views": views, "axial": 48, "bins": 48, "voxel_mm": 4},
            "calibration_ids": ["calibration_0", "calibration_1"],
        },
    )
    response = calibration.response

    tew_bounds = ((100.0, 126.0), (126.0, 154.0), (154.0, 180.0), (180.0, 206.0))
    tew_calibration_counts = np.zeros((4, 2), dtype=float)
    tew_calibration_metadata = []
    for isotope, (source, spectrum) in enumerate(
        zip(calibration_sources, response_lines)
    ):
        output = _simulate(
            run_dir,
            f"tewcal_{isotope}",
            source,
            np.zeros_like(phantom.density_g_cm3_zyx),
            spectrum,
            views=views,
            seed=seed + 60 + isotope,
            quantization_scale=quantization_scale,
            window_bounds=tew_bounds,
            cache=dataset_cache,
            cache_key=f"{phantom_name}:{views}:{quantization_scale}:tewcal:{isotope}",
        )
        tew_calibration_counts[:, isotope] = [
            output[f"pri_w{window}"].sum() for window in range(1, 5)
        ]
        tew_calibration_metadata.append(output)
    tew_calibration = fit_spectral_response(
        tew_calibration_counts,
        calibration_projection_sums,
        window_labels=tuple(f"{low:g}_{high:g}_keV" for low, high in tew_bounds),
        isotope_labels=("tc99m", "i123"),
        calibration_metadata={
            "window_bounds_kev": [list(bounds) for bounds in tew_bounds],
            "exposure_s": 10.0,
            "activity_units": "MBq",
            "count_units": "counts",
            "camera": "Discovery670",
            "collimator": "ma-lehr",
            "geometry": {"views": views, "axial": 48, "bins": 48, "voxel_mm": 4},
            "calibration_ids": ["tewcal_0", "tewcal_1"],
        },
    )

    heldout_relative_l2 = np.zeros((2, 2), dtype=float)
    z, y, x = np.indices(phantom.tc_mbq_zyx.shape)
    for isotope, spectrum in enumerate(response_lines):
        mask = (z - 24) ** 2 + (y - 10) ** 2 + (x - (18 + 12 * isotope)) ** 2 <= 3**2
        heldout_source = np.zeros_like(phantom.tc_mbq_zyx)
        heldout_source[mask] = 4.0 / mask.sum()
        heldout_output = _simulate(
            run_dir,
            f"heldout_{isotope}",
            heldout_source,
            phantom.density_g_cm3_zyx,
            spectrum,
            views=views,
            seed=seed + 40 + isotope,
            quantization_scale=quantization_scale,
            cache=dataset_cache,
            cache_key=f"{phantom_name}:{views}:{quantization_scale}:heldout:{isotope}",
        )
        model_projection = np.asarray(forward[isotope](heldout_source), dtype=float)
        heldout_primary = np.stack([heldout_output[f"pri_w{k}"] for k in (1, 2)])
        diagnostics = validate_response_holdout(
            response[:, isotope],
            np.broadcast_to(model_projection, heldout_primary.shape),
            heldout_primary,
        )
        heldout_relative_l2[:, isotope] = diagnostics["relative_l2_residuals"]
    spectral_model = SpectralAcquisitionModel(models, response)
    # Confirm CIL block composition matches the same two-window response used by EM.
    from cil.framework import BlockDataContainer

    test_images = BlockDataContainer(*[prototype.clone(), prototype.clone()])
    spectral_model.direct(test_images)

    initial = [
        np.full_like(phantom.tc_mbq_zyx, 0.01),
        np.full_like(phantom.i_mbq_zyx, 0.01),
    ]
    metrics_rows = []
    tew_outputs = {}
    tew_comparisons = {}
    tew_reconstructions: dict[str, np.ndarray] = {}
    for isotope, (source, spectrum, label) in enumerate(
        (
            (phantom.tc_mbq_zyx, response_lines[0], "tc"),
            (phantom.i_mbq_zyx, response_lines[1], "iodine"),
        )
    ):
        output = _simulate(
            run_dir,
            f"tew_parent_{isotope}",
            source,
            phantom.density_g_cm3_zyx,
            spectrum,
            views=views,
            seed=seed + 80 + isotope,
            quantization_scale=quantization_scale,
            window_bounds=tew_bounds,
            cache=dataset_cache,
            cache_key=f"{phantom_name}:{views}:{quantization_scale}:tewparent:{isotope}",
        )
        tew_outputs[label] = output
        if isotope == 0:
            lower_window, photopeak_window, upper_window = 1, 2, 3
        else:
            lower_window, photopeak_window, upper_window = 2, 3, 4
        lower_width, photopeak_width, upper_width = tew_window_widths(
            tew_bounds,
            lower_window=lower_window,
            photopeak_window=photopeak_window,
            upper_window=upper_window,
        )
        comparator = tew_comparator(
            output,
            lower_window=lower_window,
            photopeak_window=photopeak_window,
            upper_window=upper_window,
            lower_width_kev=lower_width,
            photopeak_width_kev=photopeak_width,
            upper_width_kev=upper_width,
        )
        tew_comparisons[label] = comparator
        coefficient = float(tew_calibration.response[photopeak_window - 1, isotope])
        truth = phantom.tc_mbq_zyx if isotope == 0 else phantom.i_mbq_zyx
        for method, data in (
            ("photopeak", comparator["photopeak_parent_total"]),
            ("tew", comparator["tew_corrected"]),
        ):
            images, _ = em_reconstruct(
                np.array([[coefficient]]),
                [forward[isotope]],
                data[np.newaxis, ...],
                scatter=np.zeros((1,) + data.shape, dtype=float),
                initial=[initial[isotope]],
                adjoint_models=[adjoint[isotope]],
                iterations=iterations,
            )
            tew_reconstructions[f"{method}_{label}"] = images[0]
            metrics_rows.append(
                {
                    "mode": f"{method}_{label}_parent_isolated",
                    "seed": seed,
                    "solver": "full-data Poisson EM",
                    "iterations": iterations,
                    "activity_bias_fraction": float(
                        (images[0].sum() - truth.sum()) / max(float(truth.sum()), 1e-12)
                    ),
                    "tew_clipped_count_fraction": comparator["clipped_count_fraction"],
                    "tew_clipped_pixel_fraction": comparator["clipped_pixel_fraction"],
                }
            )
    # Conventional comparators use one genuinely mixed four-window count set.
    # The parent-isolated runs above supply the expected per-isotope counts;
    # draw Poisson noise once after summing them, then retain the raw windows.
    mixed_expected = {
        f"tot_w{window}": sum(
            np.asarray(tew_outputs[label][f"tot_w{window}"])
            for label in ("tc", "iodine")
        )
        for window in range(1, 5)
    }
    mixed_rng = np.random.default_rng(seed + 220)
    mixed_counts = {
        key: mixed_rng.poisson(np.maximum(value, 0.0))
        for key, value in mixed_expected.items()
    }
    mixed_comparisons = {}
    for isotope, (label, photopeak_window, lower_window, upper_window) in enumerate(
        (("tc", 2, 1, 3), ("iodine", 3, 2, 4))
    ):
        lower_width, photopeak_width, upper_width = tew_window_widths(
            tew_bounds,
            lower_window=lower_window,
            photopeak_window=photopeak_window,
            upper_window=upper_window,
        )
        comparator = tew_comparator(
            mixed_counts,
            lower_window=lower_window,
            photopeak_window=photopeak_window,
            upper_window=upper_window,
            lower_width_kev=lower_width,
            photopeak_width_kev=photopeak_width,
            upper_width_kev=upper_width,
        )
        mixed_comparisons[label] = comparator
        coefficient = float(tew_calibration.response[photopeak_window - 1, isotope])
        truth = phantom.tc_mbq_zyx if isotope == 0 else phantom.i_mbq_zyx
        for method, data in (
            ("photopeak_mixed", comparator["photopeak_parent_total"]),
            ("tew_mixed", comparator["tew_corrected"]),
        ):
            images, _ = em_reconstruct(
                np.array([[coefficient]]),
                [forward[isotope]],
                data[np.newaxis, ...],
                scatter=np.zeros((1,) + data.shape, dtype=float),
                initial=[initial[isotope]],
                adjoint_models=[adjoint[isotope]],
                iterations=iterations,
            )
            tew_reconstructions[f"{method}_{label}"] = images[0]
            metrics_rows.append(
                {
                    "mode": f"{method}_{label}",
                    "seed": seed,
                    "solver": "independent single-isotope full-data Poisson EM",
                    "iterations": iterations,
                    "activity_bias_fraction": float(
                        (images[0].sum() - truth.sum()) / max(float(truth.sum()), 1e-12)
                    ),
                    "tew_clipped_count_fraction": comparator["clipped_count_fraction"],
                    "tew_clipped_pixel_fraction": comparator["clipped_pixel_fraction"],
                    "observation": "mixed Tc/I parent-total windows; no joint unmixing",
                }
            )
    zero_scatter = np.zeros_like(counts)
    requested_modes = ("zero", "known", "estimated") if scatter == "all" else (scatter,)
    recon_by_mode: dict[str, list[np.ndarray]] = {}
    history_by_mode: dict[str, list[float]] = {}
    additive_by_mode: dict[str, np.ndarray] = {}
    mode_update_count: dict[str, int] = {}
    update_summaries: dict[str, list[dict[str, Any]]] = {}
    refresh_seconds = 0.0
    for mode in requested_modes:
        if mode == "estimated":
            refresh_start = time.perf_counter()
            refresh_seed_sets: list[list[int]] = []

            def simulate_scatter(images: list[np.ndarray]) -> np.ndarray:
                refresh_index = len(refresh_seed_sets)
                component_scatter = []
                call_seeds = []
                for isotope, spectrum in enumerate(response_lines):
                    call_seed = scatter_refresh_seed(
                        seed - replicate_index, replicate_index, refresh_index, isotope
                    )
                    call_seeds.append(call_seed)
                    output = _simulate(
                        run_dir,
                        f"refresh_{refresh_index}_{isotope}",
                        np.maximum(images[isotope], 0.0),
                        phantom.density_g_cm3_zyx,
                        spectrum,
                        views=views,
                        seed=call_seed,
                        quantization_scale=quantization_scale,
                    )
                    component_scatter.append(
                        np.stack(
                            [
                                output.get(f"sca_w{k}", np.zeros_like(counts[k - 1]))
                                for k in (1, 2)
                            ]
                        )
                    )
                refresh_seed_sets.append(call_seeds)
                return np.sum(component_scatter, axis=0)

            reconstructions, history, updates = iterative_scatter_em(
                response,
                forward,
                counts,
                initial,
                simulate_scatter,
                adjoint_models=adjoint,
                iterations=iterations,
                refresh_iterations=(5,) if smoke else (5, 10, 15),
            )
            additive = updates[-1]["scatter"] if updates else zero_scatter
            mode_update_count[mode] = len(updates)
            update_summaries[mode] = [
                {
                    key: value
                    for key, value in update.items()
                    if key not in {"estimate", "scatter"}
                }
                for update in updates
            ]
            refresh_seconds += time.perf_counter() - refresh_start
        else:
            additive = known_scatter if mode == "known" else zero_scatter
            reconstructions, history = em_reconstruct(
                response,
                forward,
                counts,
                scatter=additive,
                initial=initial,
                adjoint_models=adjoint,
                iterations=iterations,
            )
            mode_update_count[mode] = 0
            update_summaries[mode] = []
        validate_reconstruction(reconstructions, phantom.tc_mbq_zyx.shape)
        recon_by_mode[mode] = reconstructions
        history_by_mode[mode] = history
        additive_by_mode[mode] = additive

    masks = {
        f"rod_{i}": mask for i, mask in enumerate(phantom.metadata.get("rod_masks", []))
    }
    if phantom.metadata.get("sphere_masks"):
        masks.update(
            {
                f"sphere_{i}": mask
                for i, mask in enumerate(phantom.metadata["sphere_masks"])
            }
        )
    for mode, reconstructions in recon_by_mode.items():
        metrics = activity_metrics(
            reconstructions[0],
            reconstructions[1],
            phantom.tc_mbq_zyx,
            phantom.i_mbq_zyx,
            masks=masks,
        )
        metrics.update(
            {
                "mode": mode,
                "seed": seed,
                "solver": "full-data Poisson EM",
                "iterations": iterations,
                "final_nll": history_by_mode[mode][-1],
                "elapsed_s": time.perf_counter() - started,
                "scatter_refresh_s": refresh_seconds if mode == "estimated" else 0.0,
                "scatter_updates": mode_update_count[mode],
                "refresh_seeds": str(refresh_seed_sets if mode == "estimated" else []),
                "scatter_sum": float(additive_by_mode[mode].sum()),
                "window_1_counts": float(counts[0].sum()),
                "window_2_counts": float(counts[1].sum()),
                "window_1_scatter_relative_error": float(
                    np.sum(np.abs(additive_by_mode[mode][0] - known_scatter[0]))
                    / max(float(known_scatter[0].sum()), 1.0)
                ),
                "window_2_scatter_relative_error": float(
                    np.sum(np.abs(additive_by_mode[mode][1] - known_scatter[1]))
                    / max(float(known_scatter[1].sum()), 1.0)
                ),
            }
        )
        metrics_rows.append(metrics)

    # Parent-separated reconstructions use one source's native outputs at a
    # time. Parent totals include that isotope's scatter; primary-only data do
    # not. These are controls, not another estimate of mixed-window response.
    for isotope, label in enumerate(("tc", "iodine")):
        one_parent_response = np.array([[float(response[:, isotope].sum())]])
        parent_total = np.sum(measured_parts[isotope], axis=0)[np.newaxis, ...]
        parent_scatter = np.sum(scatter_parts[isotope], axis=0)[np.newaxis, ...]
        parent_primary = np.sum(primary_parts[isotope], axis=0)[np.newaxis, ...]
        for kind, data, additive in (
            ("parent_total", parent_total, parent_scatter),
            ("parent_primary", parent_primary, np.zeros_like(parent_primary)),
        ):
            image, objective = em_reconstruct(
                one_parent_response,
                [forward[isotope]],
                data,
                scatter=additive,
                initial=[initial[isotope]],
                adjoint_models=[adjoint[isotope]],
                iterations=iterations,
            )
            truth = phantom.tc_mbq_zyx if isotope == 0 else phantom.i_mbq_zyx
            metrics_rows.append(
                {
                    "mode": f"{kind}_{label}",
                    "seed": seed,
                    "solver": "full-data Poisson EM",
                    "iterations": iterations,
                    "final_nll": objective[-1],
                    "activity_bias_fraction": float(
                        (image[0].sum() - truth.sum()) / max(float(truth.sum()), 1e-12)
                    ),
                }
            )
    save_configuration(
        run_dir,
        {
            "phantom": phantom_name,
            "water": True,
            "scatter_mode": scatter,
            "seed": seed,
            "views": views,
            "iterations": iterations,
            "window_edges_kev": [[119.4, 151.1], [151.1, 182.9]],
            "response": response.tolist(),
            "calibration_count_totals": calibration_counts.tolist(),
            "calibration_model_projection_sums": calibration_projection_sums.tolist(),
            "calibration_metadata": calibration.metadata,
            "response_singular_values": calibration.singular_values.tolist(),
            "response_condition_number": float(np.linalg.cond(response)),
            "cache_all_sirf_views": False,
            "static_mc_expectation_reused_across_seed_repeats": True,
            "static_mc_cache": {
                "origin_seed": cache_provenance["origin_seed"],
                "origin_run_dir": cache_provenance["origin_run_dir"],
                "hit_for_this_run": seed != cache_provenance["origin_seed"],
                "keys_reused": sorted(
                    key for key in dataset_cache if key != "__provenance__"
                ),
            },
            "conventional_comparators": (
                "mixed four-window Poisson counts; independent single-isotope "
                "photopeak and TEW reconstructions"
            ),
            "mixed_comparator_observation_seed": seed + 220,
            "collimator_resolution_model": (
                "omitted in pilot; set_resolution_model(0,0,False)"
            ),
            "scatter_update_records": update_summaries,
            "tew_window_bounds_kev": [list(bounds) for bounds in tew_bounds],
            "tew_response": tew_calibration.response.tolist(),
            "tew_calibration_metadata": tew_calibration.metadata,
            "solver": "full-data Poisson EM",
            "line_energies_kev": [140.5, 159.0],
            "quantization_scale": quantization_scale,
            "exposure_s_per_view": 10,
            "component_provenance": "independent per-isotope SIMIND runs",
            "calibration_ids": calibration.metadata["calibration_ids"],
            "calibration_medium": "air",
            "heldout_primary_relative_l2_residuals": heldout_relative_l2.tolist(),
        },
    )
    save_metrics(run_dir, metrics_rows)
    parent_sums = [parent_component_sums(parent_outputs, window) for window in (1, 2)]
    np.savez_compressed(
        run_dir / "parent_components.npz",
        totals=np.stack(measured_parts),
        primaries=np.stack(primary_parts),
        scatter=np.stack(scatter_parts),
        mixed_parent_totals=np.stack([item["parent_total"] for item in parent_sums]),
        mixed_primaries=np.stack([item["primary"] for item in parent_sums]),
        mixed_parent_scatter=np.stack([item["scatter"] for item in parent_sums]),
    )
    np.savez_compressed(
        run_dir / "tew_comparators.npz",
        **{f"mixed_{key}": np.asarray(value) for key, value in mixed_counts.items()},
        **{
            f"{label}_{name}": np.asarray(value)
            for label, comparison in tew_comparisons.items()
            for name, value in comparison.items()
            if name
            in {"photopeak_parent_total", "tew_scatter_estimate", "tew_corrected"}
        },
        **{
            f"mixed_{label}_{name}": np.asarray(value)
            for label, comparison in mixed_comparisons.items()
            for name, value in comparison.items()
            if name
            in {"photopeak_parent_total", "tew_scatter_estimate", "tew_corrected"}
        },
    )
    np.savez_compressed(
        run_dir / "reconstructions.npz",
        **{
            f"{mode}_{label}": np.asarray(reconstructions[index])
            for mode, reconstructions in recon_by_mode.items()
            for index, label in enumerate(("tc", "iodine"))
        },
        **tew_reconstructions,
    )
    modes_to_plot = list(recon_by_mode)
    fig, axes = plt.subplots(
        2,
        len(modes_to_plot) + 1,
        figsize=(4 * (len(modes_to_plot) + 1), 7),
        constrained_layout=True,
    )
    # The spheres occupy several axial planes (the Tc-only, iodine-only and
    # mixed spheres are deliberately separated in z). A single middle slice
    # hides the Tc-only spheres, so compare matched axial maximum projections.
    tc_arrays = [phantom.tc_mbq_zyx] + [
        recon_by_mode[mode][0] for mode in modes_to_plot
    ]
    i_arrays = [phantom.i_mbq_zyx] + [recon_by_mode[mode][1] for mode in modes_to_plot]
    upper = max(float(np.max(array)) for array in (*tc_arrays, *i_arrays))
    for column, (title, tc_image, i_image) in enumerate(
        zip(("truth", *modes_to_plot), tc_arrays, i_arrays)
    ):
        axes[0, column].imshow(
            np.max(tc_image, axis=0), vmin=0, vmax=upper, cmap="magma"
        )
        axes[0, column].set_title(f"Tc {title}")
        axes[1, column].imshow(
            np.max(i_image, axis=0), vmin=0, vmax=upper, cmap="magma"
        )
        axes[1, column].set_title(f"I {title}")
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    fig.colorbar(axes[0, 0].images[0], ax=axes, label="MBq / voxel")
    fig.savefig(run_dir / "matched_reconstructions.png", dpi=140)
    plt.close(fig)
    sphere_slices = (
        ("Tc-only sphere, z=13", "tc", 13),
        ("Mixed sphere, Tc, z=36", "tc", 36),
        ("I-only sphere, z=24", "iodine", 24),
        ("Mixed sphere, I, z=36", "iodine", 36),
    )
    if phantom_name == "spheres":
        fig, axes = plt.subplots(
            len(sphere_slices),
            len(modes_to_plot) + 1,
            figsize=(4 * (len(modes_to_plot) + 1), 12),
            constrained_layout=True,
        )
        for row, (title, label, z_slice) in enumerate(sphere_slices):
            isotope_index = 0 if label == "tc" else 1
            truth = phantom.tc_mbq_zyx if isotope_index == 0 else phantom.i_mbq_zyx
            images = [truth] + [
                recon_by_mode[mode][isotope_index] for mode in modes_to_plot
            ]
            for column, array in enumerate(images):
                axes[row, column].imshow(
                    array[z_slice], vmin=0, vmax=upper, cmap="magma"
                )
                axes[row, column].axis("off")
                if row == 0:
                    axes[row, column].set_title(("truth", *modes_to_plot)[column])
            axes[row, 0].set_ylabel(title, rotation=0, labelpad=72, va="center")
        fig.colorbar(axes[0, 0].images[0], ax=axes, label="MBq / voxel")
        fig.savefig(run_dir / "matched_reconstruction_sphere_slices.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    for row, label in enumerate(("tc", "iodine")):
        arrays = (
            phantom.tc_mbq_zyx if label == "tc" else phantom.i_mbq_zyx,
            tew_reconstructions[f"photopeak_mixed_{label}"],
            tew_reconstructions[f"tew_mixed_{label}"],
            recon_by_mode.get("known", recon_by_mode.get("zero"))[row],
        )
        for column, (array, title) in enumerate(
            zip(arrays, ("truth", "photopeak mixed", "TEW mixed", "joint"))
        ):
            axes[row, column].imshow(
                np.max(array, axis=0), vmin=0, vmax=upper, cmap="magma"
            )
            axes[row, column].set_title(f"{label} {title}")
            axes[row, column].axis("off")
    fig.savefig(run_dir / "parent_tew_photopeak_reconstructions.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    for window in range(2):
        for mode in modes_to_plot:
            profile = additive_by_mode[mode][window].sum(axis=0).sum(axis=0)
            axes[window].plot(profile, label=mode)
        axes[window].set_title(f"Window {window + 1} scatter profile")
        axes[window].legend()
    fig.savefig(run_dir / "scatter_profiles.png", dpi=140)
    plt.close(fig)
    # Keep a matched detector view and sinogram artifact for QA before larger runs.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    axes[0].imshow(counts[0, 0], cmap="magma")
    axes[0].set_title("window 1, view 0")
    axes[1].imshow(counts[0].sum(axis=1), aspect="auto", cmap="magma")
    axes[1].set_title("window 1 sinogram")
    fig.savefig(run_dir / "matched_detector_views.png", dpi=140)
    plt.close(fig)
    return run_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="run six views and one refresh"
    )
    parser.add_argument("--phantom", choices=("rods", "spheres"), default="rods")
    parser.add_argument("--scatter", choices=("zero", "known", "all"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=10, help="full-mode Poisson seeds")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    root = (
        Path(os.environ.get("SIMIND_EXAMPLES_OUTPUT", "output")) / "spectral_unmixing"
    )
    dataset_cache: dict[str, Any] = {}
    paths = [
        _run_one(
            phantom_name=args.phantom,
            scatter=args.scatter,
            seed=args.seed + offset,
            replicate_index=offset,
            smoke=args.smoke,
            root=root,
            dataset_cache=dataset_cache,
        )
        for offset in range(1 if args.smoke else args.seeds)
    ]
    print("Saved spectral unmixing run(s):")
    for path in paths:
        print(f"  {path}")
    return paths[-1]


if __name__ == "__main__":
    main()
