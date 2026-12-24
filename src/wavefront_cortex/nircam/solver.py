"""Recover the wavefront from a weak-lens pair, and fit the fixed calibration.

Both use the same Gauss-Newton iterations. In each iteration the network predicts the images,
the residual is carried back to the mirror, and a fixed number of conjugate-gradient
steps balances the fit against roughness within each mirror segment. Keeping the number
of steps fixed makes the whole retrieval a feed-forward computation of known depth.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from .calibration import N_TERMS, PRIOR_SIGMA, Calibration
from .data import WeakLensPair
from .network import ForwardPass, WeakLensNetwork

logger = logging.getLogger(__name__)

N_LENSES = 2
N_PER_LENS = 5
"""Shift x, shift y, defocus, stellar flux, and background for each lens."""

DEFAULT_SMOOTHING = 2e-3
"""Weight of the roughness penalty, per nm^2.

Much weaker smoothing lowers chi-squared further, but the maps stop repeating: with 1e-4,
maps from observations four days apart differed by 14 nm RMS rather than 3.4 nm.
"""

DEFAULT_AMPLITUDE_SMOOTHING = 0.02

# Finite-difference steps for the image shift (pixels) and defocus (micrometers).
_ALIGNMENT_STEPS = (1e-3, 1e-3, 5e-2)

# Largest change per alignment iteration. The images start within a few pixels of center, and
# a longer first step can land on a neighboring diffraction ring.
_MAX_SHIFT_PX = 3.0
_MAX_DEFOCUS_UM = 800.0

# Iterations in which the wavefront is fitted alone before the calibration terms are freed.
# Released any earlier, the terms absorb wavefront error that belongs to the mirror.
_ITERATIONS_BEFORE_TERMS = 2

# Speeds up convergence of the joint wavefront and amplitude solve. It rescales the
# search direction only, so it does not change the solution.
_AMPLITUDE_PRECONDITIONER = 3.0


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of a wavefront retrieval.

    Attributes
    ----------
    opd_nm : ndarray
        Wavefront error across the pupil, in nanometers. Its mean, tilt, and focus are
        not constrained separately from the pointing and defocus of the images.
    alignment : ndarray, shape (2, 3)
        Image shift (pixels) and defocus offset (micrometers) for each lens.
    models : ndarray, shape (2, n, n)
        Best-fitting images in the units of the data.
    chi2 : ndarray, shape (2,)
        Mean squared residual per valid pixel for each lens, in units of the variance.
    history : list of RetrievalResult
        State after each iteration, starting from the aligned flat wavefront. Empty unless
        requested.
    """

    opd_nm: np.ndarray
    alignment: np.ndarray
    models: np.ndarray
    chi2: np.ndarray
    history: list[RetrievalResult] = field(default_factory=list, repr=False)


def retrieve(
    pair: WeakLensPair,
    network: WeakLensNetwork,
    *,
    smoothing: float = DEFAULT_SMOOTHING,
    n_iterations: int = 12,
    n_cg_steps: int = 40,
    n_alignment_iterations: int = 6,
    initial_opd_nm: np.ndarray | None = None,
    keep_history: bool = False,
) -> RetrievalResult:
    """Measure the wavefront from one weak-lens pair.

    Parameters
    ----------
    pair : WeakLensPair
        Measured images.
    network : WeakLensNetwork
        Forward model, including its fixed calibration.
    smoothing : float
        Weight of the roughness penalty within each segment.
    n_iterations : int
        Gauss-Newton iterations. Chi-squared levels off after about six.
    n_cg_steps : int
        Conjugate-gradient steps per iteration.
    n_alignment_iterations : int
        Iterations that fit pointing and defocus before the wavefront is freed.
    initial_opd_nm : ndarray, optional
        Starting wavefront. The default is flat. After a large segment tilt, use
        `wavefront_cortex.nircam.starts.find_tilted_segment` instead.
    keep_history : bool
        Record the state after every iteration.

    Returns
    -------
    RetrievalResult
    """
    fit = PairFit(pair, network, smoothing, n_cg_steps, initial_opd_nm)
    for index in range(n_alignment_iterations):
        fit.align(fit_defocus=index > 0)

    history = [fit.result()] if keep_history else []
    for index in range(n_iterations):
        fit.update()
        if keep_history:
            history.append(fit.result())
            logger.info("iteration %d: chi2 = %s", index + 1, history[-1].chi2)
    return replace(fit.result(), history=history)


def fit_calibration(
    pair: WeakLensPair,
    network: WeakLensNetwork,
    *,
    smoothing: float = DEFAULT_SMOOTHING,
    amplitude_smoothing: float = DEFAULT_AMPLITUDE_SMOOTHING,
    n_iterations: int = 12,
    n_amplitude_iterations: int = 8,
    n_cg_steps: int = 40,
    n_alignment_iterations: int = 6,
) -> Calibration:
    """Fit the fixed instrument terms to one weak-lens pair.

    The geometry, blur, and lens terms are fitted together with the wavefront. The
    amplitude map is added only after those have settled, because it is flexible enough
    to imitate a geometry error if both start from zero.

    Parameters
    ----------
    pair : WeakLensPair
        Observation used for the calibration.
    network : WeakLensNetwork
        Forward model. Its own calibration is the starting point.
    smoothing, n_cg_steps, n_alignment_iterations
        As in `retrieve`.
    amplitude_smoothing : float
        Weight of the roughness penalty on the amplitude map, per percent^2.
    n_iterations, n_amplitude_iterations : int
        Gauss-Newton iterations without and with the amplitude map.

    Returns
    -------
    Calibration
    """
    fit = PairFit(pair, network, smoothing, n_cg_steps)
    for index in range(n_alignment_iterations):
        fit.align(fit_defocus=index > 0)
    for index in range(n_iterations):
        fit.update(free_terms=index >= _ITERATIONS_BEFORE_TERMS)
    logger.info("without the amplitude map: chi2 = %s", fit.result().chi2)
    for _ in range(n_amplitude_iterations):
        fit.update(amplitude_smoothing=amplitude_smoothing)
    logger.info("with the amplitude map: chi2 = %s", fit.result().chi2)
    return fit.calibration


class PairFit:
    """Mutable state shared by the iterations of one fit."""

    def __init__(self, pair, network, smoothing, n_cg_steps, initial_opd_nm=None):
        self.network = network
        self.calibration = network.calibration
        self.smoothing = smoothing
        self.n_cg_steps = n_cg_steps
        self.data = np.where(pair.masked, 0.0, pair.images)
        self.inverse_error = np.where(
            pair.masked, 0.0, 1 / np.where(pair.masked, 1.0, pair.errors)
        )
        self.valid = ~pair.masked
        shape = (network.n_pupil, network.n_pupil)
        self.opd_nm = np.zeros(shape) if initial_opd_nm is None else initial_opd_nm.copy()
        self.alignment = np.zeros((N_LENSES, 3))

    # ---------------------------------------------------------------- iterations

    def align(self, fit_defocus: bool) -> None:
        """Update pointing and defocus with the wavefront held fixed."""
        state = self._forward()
        flux, residual = self._scale_to_data(state.images)
        columns = self._small_parameter_columns(state, flux, free_terms=False)
        step = np.linalg.lstsq(columns, residual, rcond=None)[0]
        # A pointing error looks like defocus until the images overlap, so the first
        # iteration fits pointing alone.
        limit = np.array([_MAX_SHIFT_PX, _MAX_SHIFT_PX, _MAX_DEFOCUS_UM * fit_defocus])
        change = step.reshape(N_LENSES, N_PER_LENS)[:, :3]
        self.alignment = self.alignment + np.clip(change, -limit, limit)

    def update(
        self, free_terms: bool = False, amplitude_smoothing: float | None = None
    ) -> None:
        """Run one Gauss-Newton iteration.

        Parameters
        ----------
        free_terms : bool
            Also fit the calibration terms.
        amplitude_smoothing : float, optional
            If given, also fit the amplitude map with this roughness penalty.
        """
        state = self._forward()
        flux, residual = self._scale_to_data(state.images)
        columns = self._small_parameter_columns(state, flux, free_terms)
        if free_terms:
            # Priors enter the least-squares problem as extra measurements of zero.
            residual = np.concatenate([residual, -self.calibration.to_vector() / PRIOR_SIGMA])
        maps = _MapProblem(self, state, flux, columns, amplitude_smoothing)
        d_maps = maps.solve(residual, self.n_cg_steps)

        step = maps.small_parameters(residual, d_maps)
        self.opd_nm = self.opd_nm + d_maps[0]
        n_alignment = N_LENSES * N_PER_LENS
        self.alignment = (
            self.alignment + step[:n_alignment].reshape(N_LENSES, N_PER_LENS)[:, :3]
        )
        if free_terms:
            terms = self.calibration.to_vector() + step[n_alignment:]
            self.calibration = self.calibration.with_vector(terms)
        if amplitude_smoothing is not None:
            amplitude = self.amplitude_percent + d_maps[1]
            self.calibration = replace(self.calibration, amplitude_percent=amplitude)

    def result(self) -> RetrievalResult:
        """Return the current solution."""
        images = self._forward().images
        models = np.empty_like(images)
        chi2 = np.empty(N_LENSES)
        for lens in range(N_LENSES):
            (flux, background), residual = self._fit_flux(lens, images[lens])
            models[lens] = flux * images[lens] + background
            chi2[lens] = np.sum(residual**2) / self.valid[lens].sum()
        return RetrievalResult(self.opd_nm.copy(), self.alignment.copy(), models, chi2)

    @property
    def amplitude_percent(self) -> np.ndarray:
        """Amplitude map, or zeros if the calibration has none."""
        amplitude = self.calibration.amplitude_percent
        return np.zeros_like(self.opd_nm) if amplitude is None else amplitude

    # --------------------------------------------------------------- helpers

    def _forward(self, alignment=None, calibration=None) -> ForwardPass:
        return self.network.forward(
            self.opd_nm,
            self.alignment if alignment is None else alignment,
            calibration or self.calibration,
        )

    def _fit_flux(self, lens: int, image: np.ndarray):
        """Solve for stellar flux and background, and return the scaled residual."""
        weight = self.inverse_error[lens]
        design = np.stack([(image * weight).ravel(), weight.ravel()], axis=1)
        target = (self.data[lens] * weight).ravel()
        solution = np.linalg.solve(design.T @ design, design.T @ target)
        return solution, target - design @ solution

    def _scale_to_data(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fits = [self._fit_flux(lens, images[lens]) for lens in range(N_LENSES)]
        flux = np.array([solution[0] for solution, _ in fits])
        return flux, np.concatenate([residual for _, residual in fits])

    def _small_parameter_columns(self, state, flux, free_terms) -> np.ndarray:
        """Response of the scaled residual to every parameter that is not a map."""
        n_pixels = self.data[0].size
        n_alignment = N_LENSES * N_PER_LENS
        n_rows = N_LENSES * n_pixels + (N_TERMS if free_terms else 0)
        columns = np.zeros((n_rows, n_alignment + (N_TERMS if free_terms else 0)))
        scale = flux[:, None, None] * self.inverse_error

        for parameter, step in enumerate(_ALIGNMENT_STEPS):
            # Both lenses are stepped at once because neither affects the other's image.
            alignment = self.alignment.copy()
            alignment[:, parameter] += step
            change = (self._forward(alignment=alignment).images - state.images) / step
            for lens in range(N_LENSES):
                rows = slice(lens * n_pixels, (lens + 1) * n_pixels)
                columns[rows, lens * N_PER_LENS + parameter] = (scale * change)[lens].ravel()
        for lens in range(N_LENSES):
            rows = slice(lens * n_pixels, (lens + 1) * n_pixels)
            weight = self.inverse_error[lens]
            columns[rows, lens * N_PER_LENS + 3] = (state.images[lens] * weight).ravel()
            columns[rows, lens * N_PER_LENS + 4] = weight.ravel()

        if free_terms:
            terms = self.calibration.to_vector()
            for index, sigma in enumerate(PRIOR_SIGMA):
                step = 0.01 * sigma
                stepped = terms.copy()
                stepped[index] += step
                calibration = self.calibration.with_vector(stepped)
                change = (self._forward(calibration=calibration).images - state.images) / step
                column = n_alignment + index
                columns[: N_LENSES * n_pixels, column] = (scale * change).ravel()
                columns[N_LENSES * n_pixels + index, column] = 1 / sigma
        return columns


class _MapProblem:
    """Linear problem for the wavefront map, and optionally the amplitude map.

    The few non-map parameters are eliminated exactly by projecting them out of the
    residual. Leaving them in the conjugate-gradient solve would slow it badly, since a
    small image shift changes as many pixels as a tilt of the whole mirror.
    """

    def __init__(self, fit: PairFit, state, flux, columns, amplitude_smoothing):
        self.fit = fit
        self.state = state
        self.scale = flux[:, None, None] * fit.inverse_error
        self.amplitude_smoothing = amplitude_smoothing
        self.n_prior_rows = columns.shape[0] - fit.data.size

        self.column_norm = np.linalg.norm(columns, axis=0)
        self.q, self.r = np.linalg.qr(columns / self.column_norm)

        segments = fit.network.pupil.segments
        # Neighbors in different segments are left out, because real segments can sit at
        # different heights and the wavefront is free to jump between them.
        self.same_segment_y = (segments[1:] == segments[:-1]) & (segments[1:] > 0)
        self.same_segment_x = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] > 0)

    def solve(self, residual: np.ndarray, n_steps: int) -> np.ndarray:
        """Run conjugate gradients and return the change in each map."""
        current = [self.fit.opd_nm]
        precondition = [1.0]
        if self.amplitude_smoothing is not None:
            current.append(self.fit.amplitude_percent)
            precondition.append(_AMPLITUDE_PRECONDITIONER)
        precondition = np.array(precondition)[:, None, None]

        gradient = self._to_maps(self._project(residual)) - self._penalty(np.stack(current))
        solution = np.zeros_like(gradient)
        scaled = precondition * gradient
        direction = scaled.copy()
        norm = np.sum(gradient * scaled)
        for _ in range(n_steps):
            curvature = self._to_maps(self._project(self._to_residual(direction)))
            curvature = curvature + self._penalty(direction)
            length = norm / np.sum(direction * curvature)
            solution += length * direction
            gradient -= length * curvature
            scaled = precondition * gradient
            new_norm = np.sum(gradient * scaled)
            direction = scaled + new_norm / norm * direction
            norm = new_norm
        return solution * self.fit.network.pupil.mask

    def small_parameters(self, residual: np.ndarray, d_maps: np.ndarray) -> np.ndarray:
        """Solve for the eliminated parameters once the maps are known."""
        remaining = residual - self._to_residual(d_maps)
        return np.linalg.solve(self.r, self.q.T @ remaining) / self.column_norm

    def _project(self, residual: np.ndarray) -> np.ndarray:
        return residual - self.q @ (self.q.T @ residual)

    def _to_residual(self, maps: np.ndarray) -> np.ndarray:
        network = self.fit.network
        images = network.opd_to_images(self.state, maps[0])
        if len(maps) > 1:
            images = images + network.amplitude_to_images(self.state, maps[1])
        return np.concatenate([(self.scale * images).ravel(), np.zeros(self.n_prior_rows)])

    def _to_maps(self, residual: np.ndarray) -> np.ndarray:
        network = self.fit.network
        images = self.scale * residual[: self.scale.size].reshape(self.scale.shape)
        maps = [network.images_to_opd(self.state, images)]
        if self.amplitude_smoothing is not None:
            maps.append(network.images_to_amplitude(self.state, images))
        return np.stack(maps)

    def _penalty(self, maps: np.ndarray) -> np.ndarray:
        """Gradient of the roughness penalty."""
        gradient = [2 * self.fit.smoothing * self._roughness(maps[0])]
        if len(maps) > 1:
            # The small extra term pins the mean amplitude of each segment, which
            # smoothing alone leaves free to trade against the stellar flux.
            weight = 2 * self.amplitude_smoothing
            pinned = 0.01 * maps[1] * self.fit.network.pupil.mask
            gradient.append(weight * (self._roughness(maps[1]) + pinned))
        return np.stack(gradient)

    def _roughness(self, image: np.ndarray) -> np.ndarray:
        result = np.zeros_like(image)
        step_y = (image[1:] - image[:-1]) * self.same_segment_y
        result[1:] += step_y
        result[:-1] -= step_y
        step_x = (image[:, 1:] - image[:, :-1]) * self.same_segment_x
        result[:, 1:] += step_x
        result[:, :-1] -= step_x
        return result
