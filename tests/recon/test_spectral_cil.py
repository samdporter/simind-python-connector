import numpy as np
import pytest


@pytest.mark.requires_sirf
@pytest.mark.requires_cil
@pytest.mark.unit
def test_spectral_block_direct_adjoint_out_and_numpy_agreement(sirf_scene):
    from cil.framework import BlockDataContainer

    from simind_python_connector.recon.spectral import backmix, mix
    from simind_python_connector.recon.spectral_cil import SpectralAcquisitionModel

    measured, image, make_model = sirf_scene
    models = [make_model(), make_model()]
    template = measured.clone()
    for model in models:
        model.set_up(template, image)
    response = np.array([[0.8, 0.1], [0.2, 0.6], [0.0, 0.3]])
    spectral = SpectralAcquisitionModel(models, response)
    assert spectral.is_linear()
    assert spectral.norm() > 0
    x = BlockDataContainer(image.clone(), image.clone())
    y = spectral.direct(x)
    expected = mix(response, np.stack([m.direct(image).as_array() for m in models]))
    np.testing.assert_allclose(
        np.stack([part.as_array() for part in y.containers]), expected, rtol=1e-5
    )
    output = spectral.range_geometry().allocate(0)
    assert spectral.direct(x, out=output) is output
    scales = [1, 2, 3]
    residual = BlockDataContainer(
        *[template.get_uniform_copy(scale) for scale in scales]
    )
    adjoint = spectral.adjoint(residual)
    native = np.stack([part.as_array() for part in residual.containers])
    unmixed = backmix(response, native)
    for index, model in enumerate(models):
        expected_residual = template.clone()
        expected_residual.fill(unmixed[index])
        np.testing.assert_allclose(
            adjoint.containers[index].as_array(),
            model.adjoint(expected_residual).as_array(),
            rtol=1e-5,
        )
    lhs = sum(
        np.vdot(part.as_array(), residual_part.as_array())
        for part, residual_part in zip(y.containers, residual.containers)
    )
    rhs = sum(
        np.vdot(image_part.as_array(), adjoint_part.as_array())
        for image_part, adjoint_part in zip(x.containers, adjoint.containers)
    )
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0) < 1e-5
    image_out = spectral.domain_geometry().allocate(0)
    assert spectral.adjoint(residual, out=image_out) is image_out
