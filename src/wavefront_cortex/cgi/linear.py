"""Solve for the change in the pupil field that best explains the image residuals.

Each iteration of `wavefront_cortex.cgi.solver` linearizes the network and solves the
resulting least-squares problem by conjugate gradients. The gradient comes from the full model.
The curvature uses a single wavelength, which is about three times cheaper and changes only the
path to the solution. All curvature terms, including those of the pointing and flux, share that
approximation, because mixing exact and approximate terms gives steps that do not improve the
fit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import factorial
from typing import TYPE_CHECKING

import numpy as np
from scipy import fft

from .calibration import CgiCalibration
from .data import StarImage
from .instrument import MEAN_WAVELENGTH_M, PIXEL_PITCH_M, WAVELENGTHS_M
from .network import NM, PupilField, expose, pull_back, push_forward

if TYPE_CHECKING:
    from .solver import FieldFit

# Largest change per iteration. Larger ones leave the range where the model is linear.
_MAX_WAVEFRONT_NM = 120.0
_MAX_AMPLITUDE = 0.3
_MAX_STAR_PX = 4.0

# The jitter may be slightly negative, in case the calibrated charge diffusion is too large.
_JITTER_RANGE_PX2 = (-0.15, 8.0)
_JITTER_STEP_PX2 = 0.05

# Some spatial frequencies barely show in any image. Without a floor in the preconditioner,
# they take huge steps. This value, relative to the best-measured frequency, converges fastest.
_PRECONDITIONER_FLOOR = 0.05

_N_LOW_ORDERS = 12


@dataclass(frozen=True)
class Smoothing:
    """Weights of the penalties on rough maps.

    Attributes
    ----------
    wavefront_slope, wavefront_bend : float
        Penalties on differences between neighboring samples, and on their curvature.
    amplitude_slope, amplitude_bend : float
        The same for the amplitude map.
    amplitude_size : float
        Penalty on the amplitude map itself.
    """

    wavefront_slope: float = 0.0
    wavefront_bend: float = 0.0
    amplitude_slope: float = 0.0
    amplitude_bend: float = 0.0
    amplitude_size: float = 0.0


@dataclass(frozen=True)
class InstrumentTerm:
    """One number of the calibration that can be fitted together with the pupil field.

    Attributes
    ----------
    name : str
        Attribute of `CgiCalibration`.
    tolerance : float
        Expected size of the term.
    step : float
        Step for its numerical derivative.
    index : int, optional
        Position in the attribute, if that holds several values.
    """

    name: str
    tolerance: float
    step: float
    index: int | None = None

    def value(self, calibration: CgiCalibration) -> float:
        """Read the term from a calibration."""
        value = getattr(calibration, self.name)
        return float(value if self.index is None else value[self.index])

    def changed(self, calibration: CgiCalibration, change: float) -> CgiCalibration:
        """Return a calibration with the term changed."""
        value = self.value(calibration) + float(change)
        if self.index is not None:
            values = list(getattr(calibration, self.name))
            values[self.index] = value
            value = tuple(values)
        return replace(calibration, **{self.name: value})


class LinearProblem:
    """Quadratic approximation of a fit about its current pupil field.

    The unknowns are the wavefront and amplitude maps, and a few small parameters: flux,
    pointing, jitter, smooth shapes, and instrument terms. The small parameters are
    strongly coupled to the maps, so they are eliminated exactly.

    Parameters
    ----------
    fit : FieldFit
    smoothing : Smoothing
    solve_low_orders : bool
        Include smooth wavefront shapes among the small parameters.
    terms : tuple of InstrumentTerm
    """

    def __init__(
        self,
        fit: FieldFit,
        smoothing: Smoothing,
        solve_low_orders: bool = False,
        terms: tuple[InstrumentTerm, ...] = (),
    ):
        self.fit, self.smoothing, self.terms = fit, smoothing, terms
        network, state = fit.network, fit.field
        self.exact, models = fit.operators(), fit.models()
        self.fast = [
            (
                network.paths(image.lens, state, curvature=True),
                network.response(image.lens, state.jitter_px2, curvature=True),
            )
            for image in fit.images
        ]
        self.residuals, self.scales = [], []
        for image, model in zip(fit.images, models, strict=True):
            flux, residual = fit_flux(image, model)
            self.residuals.append(residual)
            self.scales.append(np.float32(flux) * image.inverse_error)
        *data, phase_gradients = self._pull_back(self.exact, self.residuals)
        penalty = self._penalty((state.wavefront_nm, state.amplitude))
        self.gradient = [d - p for d, p in zip(data, penalty, strict=True)]

        self.labels, self.columns, self.small_gradient = [], [], []
        self._add_flux_columns(models)
        self._add_turn_columns(phase_gradients, solve_low_orders)
        self._add_difference_columns()
        self._eliminate()

    # ------------------------------------------------------ small parameters

    def _add(self, label: tuple, column: list, gradient: float) -> None:
        self.labels.append(label)
        self.columns.append(column)
        self.small_gradient.append(gradient)

    def _add_flux_columns(self, models) -> None:
        for index, (image, model) in enumerate(zip(self.fit.images, models, strict=True)):
            column = self._only(index, model * image.inverse_error)
            self._add(("flux", index), column, _dot(column, self.residuals))

    def _add_turn_columns(self, phase_gradients, solve_low_orders) -> None:
        """Add parameters that change the phase: the star's position and smooth shapes."""
        network = self.fit.network

        def turn(index, phase_nm):
            paths, response = self.fast[index]
            changes = [p.phase_change(phase_nm) for p in paths]
            return self.scales[index] * push_forward(paths, response, changes)

        for index, image in enumerate(self.fit.images[1:], start=1):
            tilt = np.float32(network.tilt_nm(image.lens))
            for axis, radii in enumerate((network.row_radii, network.column_radii)):
                column = self._only(index, turn(index, tilt * radii))
                gradient = float(np.vdot(tilt * radii, phase_gradients[index]))
                self._add(("star", index - 1, axis), column, gradient)
        if solve_low_orders:
            total = sum(phase_gradients)
            for number, shape in enumerate(self.fit.low_orders):
                column = [turn(index, shape) for index in range(len(self.fit.images))]
                self._add(("shape", number), column, float(np.vdot(shape, total)))

    def _add_difference_columns(self) -> None:
        """Add parameters whose derivatives are numerical: jitter and instrument terms."""
        network, state = self.fit.network, self.fit.field
        jitter = state.jitter_px2
        others = [
            network.with_calibration(term.changed(network.calibration, term.step))
            for term in self.terms
        ]

        def differences(operators, is_fast):
            blurred, altered = [], [[] for _ in self.terms]
            for index, image in enumerate(self.fit.images):
                paths, base = operators[index][0], expose(*operators[index])
                scale, lens = self.scales[index], image.lens
                wider = network.response(lens, jitter + _JITTER_STEP_PX2, is_fast)
                blurred.append(scale * (expose(paths, wider) - base) / _JITTER_STEP_PX2)
                for column, term, other in zip(altered, self.terms, others, strict=True):
                    model = expose(
                        other.paths(lens, state, is_fast),
                        other.response(lens, jitter, is_fast),
                    )
                    column.append(scale * (model - base) / term.step)
            return [blurred, *altered]

        labels = [("jitter",), *(("instrument", number) for number in range(len(self.terms)))]
        exact, fast = differences(self.exact, False), differences(self.fast, True)
        for label, exact_column, column in zip(labels, exact, fast, strict=True):
            self._add(label, column, _dot(exact_column, self.residuals))

    def _eliminate(self) -> None:
        n_small = len(self.columns)
        self.small_gradient = np.array(self.small_gradient)
        curvature = np.zeros((n_small, n_small))
        for i in range(n_small):
            for j in range(i, n_small):
                curvature[i, j] = curvature[j, i] = _dot(self.columns[i], self.columns[j])
        for number, term in enumerate(self.terms):
            index = self.labels.index(("instrument", number))
            weight = term.tolerance**-2
            self.small_gradient[index] -= weight * term.value(self.fit.network.calibration)
            curvature[index, index] += weight
        scale = np.sqrt(np.diag(curvature)) + 1e-30
        scaled = curvature / np.outer(scale, scale) + 1e-9 * np.eye(n_small)
        self.small_inverse = np.linalg.pinv(scaled, rcond=1e-11) / np.outer(scale, scale)

    def _only(self, index, column) -> list:
        return [column if i == index else None for i in range(len(self.fit.images))]

    # ------------------------------------------------------------------ solve

    def solve(self, n_steps: int) -> tuple[list[np.ndarray], np.ndarray]:
        """Run conjugate gradients on the maps, with the small parameters eliminated.

        Returns
        -------
        maps : list of ndarray
            Changes of the wavefront and amplitude maps.
        small : ndarray
            Changes of the small parameters, in the order of ``labels``.
        """
        coupled = self._combine(self.small_inverse @ self.small_gradient)
        *shared, _ = self._pull_back(self.fast, coupled)
        reduced = [g - s for g, s in zip(self.gradient, shared, strict=True)]

        def curvature(maps):
            images = self._push(maps)
            overlap = self.small_inverse @ np.array([_dot(c, images) for c in self.columns])
            remaining = [i - c for i, c in zip(images, self._combine(overlap), strict=True)]
            *data, _ = self._pull_back(self.fast, remaining)
            return [d + p for d, p in zip(data, self._penalty(maps), strict=True)]

        maps = _conjugate_gradients(
            curvature, reduced, _Preconditioner(self.fit, self.smoothing), n_steps
        )
        images = self._push(maps)
        overlap = np.array([_dot(c, images) for c in self.columns])
        return maps, self.small_inverse @ (self.small_gradient - overlap)

    def slope(self, maps, small) -> float:
        """Rate of change of the objective along a step, from the full model's gradient."""
        return -2 * (_dot(self.gradient, maps) + float(self.small_gradient @ small))

    def objective(self) -> float:
        """Chi-squared plus penalties, from the full model and the fit's current values."""
        network, state = self.fit.network, self.fit.field
        total = 0.0
        for image, model in zip(self.fit.images, self.fit.models(), strict=True):
            _, residual = fit_flux(image, model)
            total += float(np.vdot(residual, residual))
        for term in self.terms:
            total += (term.value(network.calibration) / term.tolerance) ** 2
        maps = (state.wavefront_nm, state.amplitude)
        return total + _dot(maps, self._penalty(maps))

    def moved_field(self, start: PupilField, maps, small, fraction: float) -> PupilField:
        """Take part of a step from ``start``."""
        d_wavefront = np.clip(maps[0], -_MAX_WAVEFRONT_NM, _MAX_WAVEFRONT_NM)
        d_amplitude = np.clip(maps[1], -_MAX_AMPLITUDE, _MAX_AMPLITUDE)
        star, jitter = start.star_px.copy(), start.jitter_px2
        for change, (kind, *where) in zip(small, self.labels, strict=True):
            if kind == "star":
                star[tuple(where)] += fraction * np.clip(change, -_MAX_STAR_PX, _MAX_STAR_PX)
            elif kind == "jitter":
                jitter = float(np.clip(jitter + fraction * change, *_JITTER_RANGE_PX2))
            elif kind == "shape":
                d_wavefront = d_wavefront + np.float32(change) * self.fit.low_orders[where[0]]
        return PupilField(
            wavefront_nm=start.wavefront_nm + np.float32(fraction) * d_wavefront,
            amplitude=start.amplitude + np.float32(fraction) * d_amplitude,
            star_px=star,
            jitter_px2=jitter,
        )

    def moved_calibration(self, start: CgiCalibration, small, fraction) -> CgiCalibration:
        """Take part of a step in the instrument terms."""
        for change, (kind, *where) in zip(small, self.labels, strict=True):
            if kind == "instrument":
                start = self.terms[where[0]].changed(start, fraction * change)
        return start

    def _penalty(self, maps) -> list[np.ndarray]:
        return _penalty_gradient(maps, self.smoothing, self.fit.is_open)

    def _push(self, maps) -> list[np.ndarray]:
        images = []
        for (paths, response), scale in zip(self.fast, self.scales, strict=True):
            changes = [p.field_change(*maps) for p in paths]
            images.append(scale * push_forward(paths, response, changes))
        return images

    def _combine(self, coefficients) -> list[np.ndarray]:
        total = [np.zeros_like(r) for r in self.residuals]
        for coefficient, column in zip(coefficients, self.columns, strict=True):
            for index, values in enumerate(column):
                if values is not None:
                    total[index] += np.float32(coefficient) * values
        return total

    def _pull_back(self, operators, images) -> tuple[np.ndarray, np.ndarray, list]:
        """Carry images back to the pupil, summed for the maps and one by one for the phase."""
        wavefront, amplitude, phases = 0.0, 0.0, []
        for operator, scale, image in zip(operators, self.scales, images, strict=True):
            part = pull_back(*operator, scale * image)
            wavefront, amplitude = wavefront + part[0], amplitude + part[1]
            phases.append(part[2])
        return wavefront * self.fit.is_fitted, amplitude * self.fit.is_fitted, phases


class _Preconditioner:
    """Approximate inverse of the curvature.

    For a weak wavefront error, each spatial frequency of the pupil field appears in an image
    with a known contrast: a sine for the wavefront and a cosine for the amplitude. That makes
    the curvature a 2x2 matrix at every frequency, which is inverted here.
    """

    def __init__(self, fit: FieldFit, smoothing: Smoothing):
        network = fit.network
        size = len(fit.is_open)
        step_m = network.pupil_m[1] - network.pupil_m[0]
        rows, columns = fft.fftfreq(size, step_m), fft.rfftfreq(size, step_m)
        square = rows[:, None] ** 2 + columns[None, :] ** 2
        roughness = 4 - 2 * np.cos(2 * np.pi * rows * step_m)[:, None]
        roughness = roughness - 2 * np.cos(2 * np.pi * columns * step_m)[None, :]
        wavenumber = 2 * np.pi * NM / MEAN_WAVELENGTH_M

        phase = 2 * smoothing.wavefront_slope * roughness
        phase = phase + 2 * smoothing.wavefront_bend * roughness**2
        amplitude = 2 * smoothing.amplitude_slope * roughness + smoothing.amplitude_size
        amplitude = amplitude + 2 * smoothing.amplitude_bend * roughness**2
        cross = 0.0
        blur = network.calibration.charge_diffusion_px2 + 1 / 12
        for image in fit.images:
            magnification = network.magnification(image.lens)
            signal = image.data[image.lit] * image.inverse_error[image.lit]
            pixel_share = (magnification * step_m / PIXEL_PITCH_M) ** 2
            strength = 4 * float(np.mean(signal**2)) * pixel_share
            pixel_m = PIXEL_PITCH_M / magnification
            strength = strength * np.exp(-4 * np.pi**2 * blur * pixel_m**2 * square)
            bands = [MEAN_WAVELENGTH_M] if image.lens == "PUPIL" else WAVELENGTHS_M
            distance = network.distance_m(image.lens)
            contrast = np.mean([np.exp(1j * np.pi * w * distance * square) for w in bands], 0)
            phase = phase + strength * wavenumber**2 * contrast.imag**2
            amplitude = amplitude + strength * contrast.real**2
            cross = cross + strength * wavenumber * contrast.imag * contrast.real
        phase = phase + _PRECONDITIONER_FLOOR * phase.max()
        amplitude = amplitude + _PRECONDITIONER_FLOOR * amplitude.max()
        determinant = phase * amplitude - cross**2
        self._inverse = [
            values.astype(np.float32)
            for values in (amplitude / determinant, phase / determinant, -cross / determinant)
        ]
        # A dim part of the open aperture responds less to its wavefront.
        level = np.where(
            fit.is_open, np.abs(network.aperture.transmission + fit.field.amplitude), 1
        )
        self._scale = (fit.is_fitted / np.clip(level, 0.35, None)).astype(np.float32)
        self._is_fitted = fit.is_fitted

    def __call__(self, maps) -> list[np.ndarray]:
        shape = self._scale.shape
        phase = fft.rfft2(maps[0] * self._scale)
        amplitude = fft.rfft2(maps[1] * self._is_fitted)
        inverse_phase, inverse_amplitude, inverse_cross = self._inverse
        return [
            fft.irfft2(inverse_phase * phase + inverse_cross * amplitude, shape) * self._scale,
            fft.irfft2(inverse_cross * phase + inverse_amplitude * amplitude, shape)
            * self._is_fitted,
        ]


def fit_flux(image: StarImage, model: np.ndarray) -> tuple[float, np.ndarray]:
    """Solve for the flux of one image.

    There is no background term, because the unlit parts of the detector lie within about ten
    electrons of zero once the dark is subtracted. With a free background, noise in the maps
    would spread light over the whole detector, and a negative background would hide it.

    Returns
    -------
    flux : float
    residual : ndarray
        Data minus model, divided by the uncertainty.
    """
    scaled = model * image.inverse_error
    target = (image.data * image.inverse_error).astype(np.float32)
    flux = float(np.vdot(scaled, target)) / float(np.vdot(scaled, scaled))
    return flux, target - np.float32(flux) * scaled


def low_order_maps(radii: np.ndarray, is_open: np.ndarray) -> list[np.ndarray]:
    """Zernike polynomials from focus upward, made orthonormal over the aperture.

    Parameters
    ----------
    radii : ndarray
        Grid coordinate along either axis, in pupil radii.
    is_open : ndarray of bool

    Returns
    -------
    list of ndarray of float32
        Maps with unit RMS over the aperture, and zero outside it.
    """
    rows, columns = np.meshgrid(radii, radii, indexing="ij")
    radius, angle = np.hypot(rows, columns)[is_open], np.arctan2(rows, columns)[is_open]
    shapes = [np.ones_like(radius), radius * np.sin(angle), radius * np.cos(angle)]
    orders = [(n, m) for n in range(2, 7) for m in range(-n, n + 1, 2)][:_N_LOW_ORDERS]
    for n, m in orders:
        half_sum, half_difference = (n + abs(m)) // 2, (n - abs(m)) // 2
        radial = sum(
            (-1) ** k
            * factorial(n - k)
            / (factorial(k) * factorial(half_sum - k) * factorial(half_difference - k))
            * radius ** (n - 2 * k)
            for k in range(half_difference + 1)
        )
        shapes.append(radial * (np.cos(m * angle) if m >= 0 else np.sin(-m * angle)))
    orthonormal = np.linalg.qr(np.stack(shapes, axis=1))[0] * np.sqrt(is_open.sum())
    maps = []
    for column in range(3, len(shapes)):
        values = np.zeros(is_open.shape, np.float32)
        values[is_open] = orthonormal[:, column]
        maps.append(values)
    return maps


def _conjugate_gradients(curvature, gradient, precondition, n_steps, tolerance=1e-3):
    solution = [np.zeros_like(g) for g in gradient]
    scaled = precondition(gradient)
    direction = [s.copy() for s in scaled]
    norm = start = _dot(gradient, scaled)
    for _ in range(n_steps):
        product = curvature(direction)
        length = np.float32(norm / _dot(direction, product))
        solution = [s + length * d for s, d in zip(solution, direction, strict=True)]
        gradient = [g - length * p for g, p in zip(gradient, product, strict=True)]
        scaled = precondition(gradient)
        new_norm = _dot(gradient, scaled)
        ratio = np.float32(new_norm / norm)
        direction = [s + ratio * d for s, d in zip(scaled, direction, strict=True)]
        norm = new_norm
        if norm < tolerance**2 * start:
            break
    return solution


def _dot(first, second) -> float:
    return sum(
        float(np.vdot(a, b))
        for a, b in zip(first, second, strict=True)
        if a is not None and b is not None
    )


def _penalty_gradient(maps, smoothing: Smoothing, region: np.ndarray) -> list[np.ndarray]:
    weights = (
        (smoothing.wavefront_slope, smoothing.wavefront_bend, 0.0),
        (smoothing.amplitude_slope, smoothing.amplitude_bend, smoothing.amplitude_size),
    )
    parts = []
    for values, (slope, bend, size) in zip(maps, weights, strict=True):
        rough = _roughness(values, region)
        part = np.float32(2 * slope) * rough + np.float32(size) * values
        if bend:
            part = part + np.float32(2 * bend) * _roughness(rough, region)
        parts.append(part)
    return parts


def _roughness(values: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Sum of differences from the four neighbors.

    The two maps mean different things in the open and shadowed regions, so neighbors across
    the boundary are skipped.
    """
    result = np.zeros_like(values)
    for axis in (0, 1):
        low, high = [slice(None)] * 2, [slice(None)] * 2
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        step = (values[high] - values[low]) * (region[high] == region[low])
        result[high] += step
        result[low] -= step
    return result
