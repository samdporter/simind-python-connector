"""Spectral mixing of energy-specific SIRF models with CIL block containers.

Imports of CIL and SIRF stay inside construction and execution methods so the
core package remains usable without either optional dependency.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .spectral import _response


class SpectralAcquisitionModel:
    """Compose isotope-specific SIRF models and a window response matrix.

    The model domain is a CIL block of isotope image geometries and its range
    is a CIL block of window acquisition geometries. Models must share a
    projection shape and each response column maps one isotope into windows.
    """

    def __init__(self, models: Sequence[Any], response: Any) -> None:
        self.models = tuple(models)
        self.response = _response(response, full_rank=True)
        if len(self.models) != self.response.shape[1]:
            raise ValueError("one acquisition model is required per response column")
        if not self.models:
            raise ValueError("at least one acquisition model is required")

    def _containers(self, x: Any, expected: int | None = None) -> tuple[Any, ...]:
        items = getattr(x, "containers", None)
        if items is None:
            items = getattr(x, "_containers", None)
        if items is None:
            try:
                items = tuple(x)
            except TypeError as exc:
                raise ValueError(
                    "spectral input must be a CIL block container"
                ) from exc
        count = len(self.models) if expected is None else expected
        if len(items) != count:
            raise ValueError(f"expected {count} block components")
        return tuple(items)

    def domain_geometry(self) -> Any:
        from cil.framework import BlockGeometry

        return BlockGeometry(*[model.domain_geometry() for model in self.models])

    def range_geometry(self) -> Any:
        from cil.framework import BlockGeometry

        template = self.models[0].range_geometry()
        return BlockGeometry(*[template for _ in range(self.response.shape[0])])

    @staticmethod
    def _shape(value: Any) -> tuple[int, ...] | None:
        shape = getattr(value, "shape", None)
        if shape is None:
            return None
        return tuple(int(size) for size in shape)

    def _check_shapes(
        self, items: tuple[Any, ...], geometries: Sequence[Any], label: str
    ) -> None:
        for index, (item, geometry) in enumerate(zip(items, geometries)):
            expected = self._shape(geometry)
            actual = self._shape(item)
            if expected is not None and actual is not None and actual != expected:
                raise ValueError(
                    f"{label} block {index} has shape {actual}; expected {expected}"
                )

    @staticmethod
    def _array(value: Any) -> np.ndarray:
        return np.asarray(value.as_array() if hasattr(value, "as_array") else value)

    @staticmethod
    def _fill(geometry: Any, values: np.ndarray) -> Any:
        result = geometry.allocate(0)
        result.fill(values)
        return result

    def direct(self, x: Any, out: Any = None) -> Any:
        from cil.framework import BlockDataContainer

        components = self._containers(x)
        self._check_shapes(
            components,
            [model.domain_geometry() for model in self.models],
            "image",
        )
        projections = [
            self._array(model.direct(image))
            for model, image in zip(self.models, components)
        ]
        if any(p.shape != projections[0].shape for p in projections[1:]):
            raise ValueError(
                "isotope acquisition models must have matching range shapes"
            )
        mixed = np.tensordot(self.response, np.stack(projections), axes=(1, 0))
        template_geometry = self.models[0].range_geometry()
        result = BlockDataContainer(
            *[self._fill(template_geometry, window) for window in mixed]
        )
        if out is not None:
            for target, source in zip(
                self._containers(out, self.response.shape[0]),
                self._containers(result, self.response.shape[0]),
            ):
                target.fill(source.as_array())
            return out
        return result

    def adjoint(self, y: Any, out: Any = None) -> Any:
        from cil.framework import BlockDataContainer

        windows = self._containers(y, self.response.shape[0])
        range_geometries = [model.range_geometry() for model in self.models]
        expected_shapes = [self._shape(geometry) for geometry in range_geometries]
        if any(
            shape is not None and shape != expected_shapes[0]
            for shape in expected_shapes[1:]
        ):
            raise ValueError(
                "isotope acquisition models must have matching range geometries"
            )
        self._check_shapes(windows, [range_geometries[0]] * len(windows), "window")
        arrays = np.stack([self._array(window) for window in windows])
        unmixed = np.tensordot(self.response.T, arrays, axes=(1, 0))
        images = [
            model.adjoint(self._fill(model.range_geometry(), residual))
            for model, residual in zip(self.models, unmixed)
        ]
        result = BlockDataContainer(*images)
        if out is not None:
            for target, source in zip(
                self._containers(out, self.response.shape[1]), images
            ):
                target.fill(source.as_array())
            return out
        return result

    def norm(self) -> float:
        """Return a safe operator norm bound for CIL step-size selection."""
        model_norms = []
        for model in self.models:
            norm = getattr(model, "norm", None)
            if not callable(norm):
                raise NotImplementedError("all SIRF models must provide norm()")
            model_norms.append(float(norm()))
        return float(np.linalg.norm(self.response, ord=2) * max(model_norms))

    def is_linear(self) -> bool:
        return all(getattr(model, "is_linear", lambda: True)() for model in self.models)
