"""Recover CGI's pupil field from one set of images, and calibrate the instrument."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize_scalar

from .calibration import CgiCalibration
from .data import StarImage
from .linear import InstrumentTerm, LinearProblem, Smoothing, fit_flux, low_order_maps
from .network import CgiNetwork, PupilField, expose, push_forward

logger = logging.getLogger(__name__)

FIRM = Smoothing(wavefront_slope=3e-4, amplitude_slope=6.0, amplitude_size=5.0)
"""For the first iterations, while the wavefront is far from the answer."""

POLISHED = Smoothing(wavefront_bend=7e-4, amplitude_bend=6.0, amplitude_size=0.2)
"""For the remaining iterations, from the power spectrum of polished optics.

As a prior, it expects 8 nm RMS at 40-60 cycles per pupil and less power on finer scales. That
is within a factor of two of the power in the retrieved maps. It hardly affects larger scales,
which the images measure well.

Weaker smoothing lowers chi-squared, even for exposures that were left out, because effects
that the model lacks repeat in every exposure, and the maps can absorb them. The wavefront gets
worse, however. Over all scales, its error in simulations and the difference between repeated
visits both more than double.
"""

DEFAULT_SCHEDULE = ((FIRM, 5, 15), (POLISHED, 2, 30), (POLISHED, 5, 40))
"""Smoothing, iterations, and conjugate-gradient steps of each stage."""

INSTRUMENT_TERMS = (
    InstrumentTerm("detector_shift_mm", tolerance=5.0, step=0.02),
    InstrumentTerm("pupil_lens_shift_mm", tolerance=5.0, step=0.05),
    InstrumentTerm("pupil_lens_offset", tolerance=0.5, step=0.02, index=0),
    InstrumentTerm("pupil_lens_offset", tolerance=0.5, step=0.02, index=1),
    InstrumentTerm("charge_diffusion_px2", tolerance=1.0, step=0.02),
)
"""Terms fitted by `fit_instrument`."""

OPTICAL_TERMS = (
    InstrumentTerm("beam_diameter_percent", tolerance=1.0, step=0.02),
    *(InstrumentTerm("focal_length_percent", 0.1, 0.01, index) for index in range(4)),
)
"""Further terms that test the prescription.

The images barely constrain some combinations of them, such as a larger beam with all distances
scaled to match. The tolerances decide those.
"""


@dataclass(frozen=True)
class CgiResult:
    """Outcome of a retrieval.

    Attributes
    ----------
    field : PupilField
        Retrieved wavefront, amplitude, pointing, and jitter.
    chi2 : ndarray, shape (5,)
        Mean squared residual per lit pixel for each lens, in units of the variance.
    models : list of ndarray
        Best-fitting images in electrons.
    history : list of float
        Mean chi-squared of the defocused images after each iteration.
    """

    field: PupilField
    chi2: np.ndarray
    models: list[np.ndarray]
    history: list[float] = field(default_factory=list, repr=False)


def retrieve(
    images: list[StarImage],
    network: CgiNetwork,
    *,
    schedule: tuple[tuple[Smoothing, int, int], ...] = DEFAULT_SCHEDULE,
    start: PupilField | None = None,
    dark_shadows: bool = False,
) -> CgiResult:
    """Measure the pupil field from a pupil image and four defocused images.

    Parameters
    ----------
    images : list of StarImage
        One image per lens, from `wavefront_cortex.cgi.data.read_state`.
    network : CgiNetwork
        Forward model with its fixed calibration.
    schedule : tuple
        Smoothing, number of iterations, and conjugate-gradient steps of each stage.
    start : PupilField, optional
        Starting field. The default is flat.
    dark_shadows : bool
        Assume that no light reaches the shadows of the secondary mirror and its supports.
        This is the usual assumption, and is here for comparison.

    Returns
    -------
    CgiResult
    """
    fit = FieldFit(images, network, start, dark_shadows)
    fit.align()
    history = []
    for stage, (smoothing, n_iterations, n_steps) in enumerate(schedule):
        for _ in range(n_iterations):
            fit.update(smoothing, n_steps, solve_low_orders=stage == 0)
            history.append(float(fit.chi2()[1:].mean()))
            logger.info("iteration %d: chi2 = %.2f", len(history), history[-1])
    return CgiResult(fit.field, fit.chi2(), fit.scaled_models(), history)


def predict_exposure(
    images: list[StarImage], network: CgiNetwork, field: PupilField
) -> np.ndarray:
    """Compare a retrieved field with images that were not used to retrieve it.

    The star drifts between exposures and its brightness is not known in advance, so the
    pointing, jitter, and flux are fitted again. The field is not.

    Parameters
    ----------
    images : list of StarImage
    network : CgiNetwork
    field : PupilField

    Returns
    -------
    ndarray, shape (5,)
        Mean squared residual per lit pixel for each lens, in units of the variance.
    """
    fit = FieldFit(images, network, field)
    fit.align(4)
    paths = [network.paths(image.lens, fit.field) for image in images]

    def chi2(jitter_px2):
        models = [
            expose(p, network.response(image.lens, float(jitter_px2)))
            for p, image in zip(paths, images, strict=True)
        ]
        return measure_chi2(images, models)

    options = {"maxiter": 9}
    best = minimize_scalar(
        lambda jitter_px2: chi2(jitter_px2)[1:].sum(),
        bounds=(-0.1, 1.5),
        method="bounded",
        options=options,
    )
    return chi2(best.x)


def measure_chi2(images: list[StarImage], models: list[np.ndarray]) -> np.ndarray:
    """Mean squared residual in the lit pixels of each image, with the flux fitted.

    Parameters
    ----------
    images : list of StarImage
    models : list of ndarray
        Predicted images for any flux.
    """
    values = []
    for image, model in zip(images, models, strict=True):
        _, residual = fit_flux(image, model)
        values.append(np.mean(residual[image.lit] ** 2))
    return np.array(values)


def fit_instrument(
    fit: FieldFit,
    n_iterations: int = 10,
    terms: tuple[InstrumentTerm, ...] = INSTRUMENT_TERMS,
) -> CgiCalibration:
    """Fit the instrument terms and the pupil field together.

    Fitting them in turn would fail, because the field adapts to a wrong geometry and hides
    the error.

    Parameters
    ----------
    fit : FieldFit
        A fit in progress. Its network and field are updated.
    n_iterations : int
    terms : tuple of InstrumentTerm

    Returns
    -------
    CgiCalibration
    """
    for index in range(n_iterations):
        fit.update(POLISHED, 30, terms=terms)
        values = [round(term.value(fit.network.calibration), 4) for term in terms]
        chi2 = fit.chi2()[1:].mean()
        logger.info("instrument iteration %d: chi2 = %.3f, %s", index + 1, chi2, values)
    return fit.network.calibration


class FieldFit:
    """Images, network, and current pupil field of a fit in progress.

    Parameters
    ----------
    images : list of StarImage
    network : CgiNetwork
    start : PupilField, optional
        The default is flat.
    dark_shadows : bool
        Keep the shadows free of light.
    """

    def __init__(
        self,
        images: list[StarImage],
        network: CgiNetwork,
        start: PupilField | None = None,
        dark_shadows: bool = False,
    ):
        self.images = images
        self.network = network
        self.field = start or PupilField.flat(network.aperture)
        self.is_open = network.aperture.is_open
        self.is_fitted = self.is_open if dark_shadows else np.ones_like(self.is_open)
        self.low_orders = low_order_maps(network.aperture.radii, self.is_open)
        self._kept = None

    def align(self, n_iterations: int = 6) -> None:
        """Fit the star's position in each defocused image with the wavefront held fixed."""
        network = self.network
        for _ in range(n_iterations):
            star = self.field.star_px.copy()
            for index, image in enumerate(self.images[1:]):
                paths = network.paths(image.lens, self.field, curvature=True)
                response = network.response(image.lens, self.field.jitter_px2, curvature=True)
                model = expose(paths, response)
                flux, residual = fit_flux(image, model)
                tilt = np.float32(network.tilt_nm(image.lens))
                columns = [model]
                for radii in (network.row_radii, network.column_radii):
                    changes = [p.phase_change(tilt * radii) for p in paths]
                    columns.append(flux * push_forward(paths, response, changes))
                design = np.stack([(c * image.inverse_error).ravel() for c in columns], axis=1)
                step = np.linalg.lstsq(design, residual.ravel(), rcond=None)[0][1:]
                star[index] += np.clip(step, -6, 6)
            self.field = replace(self.field, star_px=star)

    def _evaluate(self) -> tuple[list, list[np.ndarray]]:
        """Propagate the current field, unless that has just been done."""
        kept, current = self._kept, (self.field, self.network)
        if kept is None or any(a is not b for a, b in zip(kept[0], current, strict=True)):
            field, network = current
            operators = [
                (
                    network.paths(image.lens, field),
                    network.response(image.lens, field.jitter_px2),
                )
                for image in self.images
            ]
            self._kept = current, operators, [expose(*operator) for operator in operators]
        return self._kept[1:]

    def operators(self) -> list[tuple]:
        """Light paths and pixel response of each image, for the linearized passes."""
        return self._evaluate()[0]

    def models(self) -> list[np.ndarray]:
        """Predicted images for unit flux."""
        return self._evaluate()[1]

    def scaled_models(self) -> list[np.ndarray]:
        """Predicted images in electrons."""
        pairs = zip(self.images, self.models(), strict=True)
        return [np.float32(fit_flux(image, model)[0]) * model for image, model in pairs]

    def chi2(self) -> np.ndarray:
        """Mean squared residual in the lit pixels of each image."""
        return measure_chi2(self.images, self.models())

    def update(
        self,
        smoothing: Smoothing,
        n_steps: int,
        solve_low_orders: bool = False,
        terms: tuple[InstrumentTerm, ...] = (),
    ) -> float:
        """Run one Gauss-Newton iteration.

        Parameters
        ----------
        smoothing : Smoothing
        n_steps : int
            Conjugate-gradient steps.
        solve_low_orders : bool
            Solve focus, astigmatism, and other smooth shapes directly. Conjugate gradients
            would need many steps to build them up.
        terms : tuple of InstrumentTerm
            Instrument terms to fit as well.

        Returns
        -------
        float
            Fraction of the step that was taken, or zero if no step improved the fit.
        """
        problem = LinearProblem(self, smoothing, solve_low_orders, terms)
        maps, small = problem.solve(n_steps)
        start, network = self.field, self.network

        def move(fraction):
            self.field = problem.moved_field(start, maps, small, fraction)
            if terms:
                self.network = network.with_calibration(
                    problem.moved_calibration(network.calibration, small, fraction)
                )
            return problem.objective()

        before, slope = problem.objective(), problem.slope(maps, small)
        fraction, value = 1.0, move(1.0)
        # Full steps overshoot, mostly because the pupil image depends on the square of the
        # faint light in the shadows. Try the minimum of the parabola through the start, its
        # slope, and the latest trial.
        for _ in range(4):
            bend = (value - before - slope * fraction) / fraction**2
            best = -slope / (2 * bend) if bend > 0 else 2 * fraction
            best = float(np.clip(best, 0.15 * fraction, 1.6))
            if value < before and abs(best / fraction - 1) < 0.2:
                return fraction
            trial = move(best)
            if value < before and value <= trial:
                move(fraction)
                return fraction
            fraction, value = best, trial
        if value < before:
            return fraction
        self.field, self.network = start, network
        return 0.0


def remove_pointing(
    wavefront_nm: np.ndarray, radii: np.ndarray, region: np.ndarray, focus: bool = True
) -> np.ndarray:
    """Subtract piston, tilt, and focus before comparing wavefront maps.

    Tilt is degenerate with the pointing, and focus with the distance to the detector.

    Parameters
    ----------
    wavefront_nm : ndarray
    radii : ndarray
        Grid coordinate along either axis, in pupil radii.
    region : ndarray of bool
        Samples used for the fit.
    focus : bool
        Set to False to keep focus.

    Returns
    -------
    ndarray
    """
    rows, columns = np.meshgrid(radii, radii, indexing="ij")
    terms = [np.ones_like(rows), rows, columns] + ([rows**2 + columns**2] if focus else [])
    design = np.stack(terms, axis=-1)
    solution = np.linalg.lstsq(design[region], wavefront_nm[region], rcond=None)[0]
    return wavefront_nm - design @ solution
