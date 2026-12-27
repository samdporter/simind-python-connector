"""Short real-engine checks of spectral windows and installed spectra."""

import os
from pathlib import Path

import numpy as np
import pytest


pytestmark = [
    pytest.mark.integration,
    pytest.mark.validation,
    pytest.mark.requires_simind,
]


def _acquire(
    tmp_path,
    phantom,
    spectra,
    *,
    window_bounds=((119.4, 151.1), (151.1, 182.9)),
):
    from examples._spectral import reference_energy_kev, simulate_components
    from simind_python_connector import SimindPythonConnector, configs
    from simind_python_connector.physics import (
        EmissionComponent,
        configure_simind_spectrum,
    )
    from simind_python_connector.utils.interfile import ProjectionGeometry

    geometry = ProjectionGeometry(
        num_projections=6,
        extent_deg=360.0,
        direction="CW",
        start_angle_deg=180.0,
        radius_mm=250.0,
        radii_mm=None,
        num_bins=48,
        num_axial=48,
        bin_size_mm=4.0,
        axial_size_mm=4.0,
        image_duration_s=10.0,
    )
    call_records = []

    def run_component(name, source, spectrum, activity_mbq):
        connector = SimindPythonConnector(
            configs.get("Discovery670.yaml"), tmp_path / name, f"spectral_{name}"
        )
        connector.configure_acquisition(geometry)
        connector.quantization_scale = 0.003
        connector.add_runtime_switch("CA", 2)
        connector.add_runtime_switch("NN", 1)
        connector.add_config_value(19, 2)
        connector.add_config_value(53, 0)
        connector.add_config_value(25, activity_mbq * geometry.image_duration_s)
        connector.add_config_value(84, 1)  # SCATTWIN, order 0 in both windows
        configure_simind_spectrum(
            connector,
            spectrum,
            window_low_kev=[low for low, _ in window_bounds],
            window_high_kev=[high for _, high in window_bounds],
            collimator="ma-lehr",
        )
        connector.add_config_value(1, -reference_energy_kev(spectrum))
        connector.configure_voxel_phantom(
            source,
            phantom.density_g_cm3_zyx,
            phantom.voxel_size_mm,
            mu_map_type="density",
        )
        outputs = connector.run()
        keys = tuple(outputs)
        call_records.append((name, activity_mbq, keys))
        for index in range(1, len(window_bounds) + 1):
            primary = outputs[f"pri_w{index}"].projection
            scatter = outputs[f"sca_w{index}"].projection
            total = outputs[f"tot_w{index}"].projection
            np.testing.assert_allclose(
                primary + scatter,
                total,
                rtol=1e-6,
                atol=1e-5,
            )
        return outputs

    components = [EmissionComponent(name, spectra[name]) for name in ("tc99m", "i123")]
    result = simulate_components(run_component, phantom, components)
    assert [key for key in result.total_outputs if key.startswith("tot_w")] == [
        f"tot_w{index}" for index in range(1, len(window_bounds) + 1)
    ]
    assert [record[0] for record in call_records] == ["tc99m", "i123"]
    simulated_activity = sum(record[1] for record in call_records)
    assert np.isclose(simulated_activity, phantom.total_activity_mbq)
    return result, call_records


def _save_qa(arrays, filename, panel_labels=("w1", "w2")):
    from PIL import Image, ImageDraw

    panels = []
    for array in arrays:
        panels.extend((array[0], array[:, array.shape[1] // 2, :].T))
    scaled_panels = [np.log1p(panel) for panel in panels]
    common_max = max((float(panel.max()) for panel in scaled_panels), default=0.0)
    panel_images = []
    for scaled in scaled_panels:
        if common_max > 0:
            scaled = scaled / common_max
        panel_images.append(
            Image.fromarray(np.uint8(np.flipud(scaled) * 255))
            .convert("RGB")
            .resize((384, 384))
        )
    canvas = Image.new("RGB", (768, 768), "white")
    for index, panel in enumerate(panel_images):
        canvas.paste(panel, ((index % 2) * 384, (index // 2) * 384))
    draw = ImageDraw.Draw(canvas)
    labels = tuple(
        label
        for panel_label in panel_labels
        for label in (
            f"{panel_label} detector view 0",
            f"{panel_label} central sinogram",
        )
    )
    for index, label in enumerate(labels):
        x, y = (index % 2) * 384, (index // 2) * 384
        draw.rectangle((x, y, x + 190, y + 18), fill="white")
        draw.text((x + 4, y + 2), label, fill="black")
    filename.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(filename)


@pytest.mark.requires_simind
def test_spectral_rods_two_window_smoke(tmp_path):
    from examples._spectral import discrete_line, rods_phantom

    phantom = rods_phantom(water=True)
    spectra = {
        "tc99m": discrete_line("tc99m_1405_smoke", 140.5),
        "i123": discrete_line("i123_1590_smoke", 159.0),
    }
    result, calls = _acquire(tmp_path, phantom, spectra)
    arrays = [
        np.asarray(result.total_outputs[f"tot_w{index}"].projection, dtype=float)
        for index in (1, 2)
    ]
    assert all(
        a.shape == (6, 48, 48) and np.isfinite(a).all() and np.all(a >= 0)
        for a in arrays
    )
    assert all(float(array.sum()) > 0 for array in arrays)
    output = Path("output/spectral_unmixing/spectral_smoke_qa.png")
    _save_qa(arrays, output)
    print(
        "SIMIND V8.0 discrete-line smoke, 6 views, CA=2, NN=1, 10 s/view, "
        f"window_order={list(result.total_outputs)}, "
        f"shapes={[a.shape for a in arrays]}, "
        f"window_totals={[float(a.sum()) for a in arrays]}, calls={calls}, "
        f"QA={output.resolve()}"
    )


@pytest.mark.requires_simind
def test_spectral_rods_full_installed_spectra_smoke(tmp_path):
    from examples._spectral import (
        load_isd_spectrum,
        rods_phantom,
        spectrum_yield_in_window,
    )

    smc_dir = Path(os.environ.get("SIMIND_SMC_DIR", "simind/smc_dir"))
    spectra = {
        name: load_isd_spectrum(smc_dir / f"{name}.isd") for name in ("tc99m", "i123")
    }
    assert spectrum_yield_in_window(spectra["tc99m"], 119.4, 151.1) > 0
    assert spectrum_yield_in_window(spectra["i123"], 151.1, 182.9) > 0
    phantom = rods_phantom(water=True)
    result, calls = _acquire(tmp_path, phantom, spectra)
    arrays = [
        np.asarray(result.total_outputs[f"tot_w{index}"].projection, dtype=float)
        for index in (1, 2)
    ]
    assert all(
        a.shape == (6, 48, 48) and np.isfinite(a).all() and np.all(a >= 0)
        for a in arrays
    )
    output = Path("output/spectral_unmixing/spectral_full_spectrum_smoke_qa.png")
    _save_qa(arrays, output)
    tc_window_yields = [
        spectrum_yield_in_window(spectra["tc99m"], low, high)
        for low, high in ((119.4, 151.1), (151.1, 182.9))
    ]
    i_window_yields = [
        spectrum_yield_in_window(spectra["i123"], low, high)
        for low, high in ((119.4, 151.1), (151.1, 182.9))
    ]
    print(
        "SIMIND V8.0 full ISD smoke: "
        f"yields={{'tc99m': {spectra['tc99m'].yields_per_decay.sum():.6g}, "
        f"'i123': {spectra['i123'].yields_per_decay.sum():.6g}}}, "
        f"window_yields={{'tc99m': {tc_window_yields}, 'i123': {i_window_yields}}}, "
        f"window_totals={[float(a.sum()) for a in arrays]}, calls={calls}, "
        f"QA={output.resolve()}"
    )


@pytest.mark.requires_simind
def test_spectral_tew_windows_are_separate_comparator(tmp_path):
    from examples._spectral import (
        discrete_line,
        parent_component_sums,
        rods_phantom,
        tew_comparator,
    )

    phantom = rods_phantom(water=True)
    spectra = {
        "tc99m": discrete_line("tc99m_tew", 140.5),
        "i123": discrete_line("i123_tew", 159.0),
    }
    window_bounds = ((100.0, 126.0), (126.0, 154.0), (154.0, 180.0))
    result, calls = _acquire(tmp_path, phantom, spectra, window_bounds=window_bounds)
    comparator = tew_comparator(
        result.total_outputs,
        lower_window=1,
        photopeak_window=2,
        upper_window=3,
        lower_width_kev=window_bounds[0][1] - window_bounds[0][0],
        photopeak_width_kev=window_bounds[1][1] - window_bounds[1][0],
        upper_width_kev=window_bounds[2][1] - window_bounds[2][0],
    )
    assert all(
        result.total_outputs[f"tot_w{index}"].projection.shape == (6, 48, 48)
        for index in (1, 2, 3)
    )
    parent_sums = parent_component_sums(result.component_outputs, 2)
    np.testing.assert_allclose(
        parent_sums["primary"] + parent_sums["scatter"],
        parent_sums["parent_total"],
        rtol=1e-6,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        parent_sums["parent_total"],
        result.total_outputs["tot_w2"].projection,
        rtol=1e-6,
        atol=1e-5,
    )
    assert np.all(comparator["tew_corrected"] >= 0)
    assert 0 <= comparator["clipped_pixel_fraction"] <= 1
    qa_path = Path("output/spectral_unmixing/spectral_tew_smoke_qa.png")
    _save_qa(
        [
            comparator["photopeak_parent_total"],
            comparator["tew_scatter_estimate"],
        ],
        qa_path,
        panel_labels=("photopeak", "TEW scatter estimate"),
    )
    print(
        "SIMIND V8.0 separate TEW comparator: ",
        f"windows={window_bounds}, components={calls}, parent photopeak total="
        f"{float(comparator['photopeak_parent_total'].sum()):.6g}, "
        f"TEW estimate={float(comparator['tew_scatter_estimate'].sum()):.6g}, "
        f"clipped_counts={comparator['clipped_count_fraction']:.6g}, "
        f"clipped_pixels={comparator['clipped_pixel_fraction']:.6g}",
        f"QA={qa_path.resolve()}",
    )
