"""Measure the aberrations of the defocus lenses from several visits at once.

All visits share one map per lens, and each visit has its own pupil field. Fitting the maps and
the fields in turn would fail, because a field adapts to wrong maps and hides their error.
Every iteration therefore solves for both together. The coefficients of the maps join the other
small unknowns (flux, pointing, and jitter), which are eliminated exactly within the
conjugate-gradient steps on the fields.
"""

from __future__ import annotations

import logging

import numpy as np

from .instrument import DEFOCUS_LENSES
from .lens_maps import LensMaps, iterate_terms, list_terms
from .linear import LinearProblem, Smoothing, _conjugate_gradients, _dot, _Preconditioner
from .solver import POLISHED, FieldFit, mean_defocused, search_line

logger = logging.getLogger(__name__)

_EXPECTED_NM = {2: 5.0, 3: 4.0, 4: 4.0, 5: 2.0}


def expected_size_nm(order: int) -> np.ndarray:
    """Return the expected size of each coefficient, about twice what JPL measured.

    The fit penalizes larger ones. This settles the part of the maps that no image shows, such
    as an aberration that all lenses share.
    """
    return np.array(
        [_EXPECTED_NM.get(n, 1.5 * (6 / max(n, 6)) ** 1.5) for n, _ in list_terms(order)]
    )


def measure_lens_maps(
    fits: list[FieldFit],
    beam: np.ndarray,
    orders: tuple[int, ...] = (6, 10, 14),
    n_iterations: int = 4,
) -> LensMaps:
    """Fit the maps, starting from perfect lenses and adding finer terms in stages.

    Parameters
    ----------
    fits : list of FieldFit
        One fit per visit, with a field that was retrieved for perfect lenses. The fits are
        updated.
    beam : ndarray, shape (4, 2)
        Place of the beam on the lenses that the maps refer to, from
        `wavefront_cortex.cgi.lens_maps.locate_beam`.
    orders : tuple of int
        Highest Zernike order of each stage.
    n_iterations : int
        Iterations in each stage.
    """
    coefficients = np.zeros((len(DEFOCUS_LENSES), 0))
    for order in orders:
        missing = len(list_terms(order)) - coefficients.shape[1]
        maps = LensMaps(np.pad(coefficients, ((0, 0), (0, missing))), beam)
        for fit in fits:
            fit.network = fit.network.with_lens_maps(maps)
        joint = LensMapFit(fits)
        for _ in range(n_iterations):
            if not joint.update():
                break
        coefficients = joint.maps.coefficients_nm
        logger.info("maps of order %d: chi2 = %s", order, np.round(joint.chi2(), 3))
    return joint.maps


class LensMapFit:
    """Lens maps and pupil fields of a joint fit in progress.

    Parameters
    ----------
    fits : list of FieldFit
        One fit per visit. Their networks need a calibration with lens maps, the same for all,
        which can be zero to start with.
    smoothing : Smoothing
        Of the pupil fields.

    Attributes
    ----------
    maps : LensMaps
        Current maps.
    """

    def __init__(self, fits: list[FieldFit], smoothing: Smoothing = POLISHED):
        self.fits, self.smoothing = fits, smoothing
        self.maps: LensMaps = fits[0].network.calibration.lens_maps
        self.expected_nm = expected_size_nm(self.maps.order)

    def update(self, n_steps: int = 40) -> float:
        """Run one Gauss-Newton iteration, and return the fraction of the step taken."""
        problem = _JointProblem(self)
        fields, small = problem.solve(n_steps)
        starts = [(fit.field, fit.network) for fit in self.fits]
        start = self.maps
        change = small[: start.coefficients_nm.size].reshape(start.coefficients_nm.shape)

        def move(fraction: float) -> float:
            self.maps = LensMaps(start.coefficients_nm + fraction * change, start.beam)
            for part, fit, (field, network), own_fields, own_small in zip(
                problem.parts, self.fits, starts, fields, problem.split(small), strict=True
            ):
                fit.network = network.with_lens_maps(self.maps)
                fit.field = part.moved_field(field, own_fields, own_small, fraction)
            return problem.objective()

        before, slope = problem.objective(), problem.slope(fields, small)
        fraction = search_line(move, before, slope)
        if not fraction:
            self.maps = start
            for fit, (field, network) in zip(self.fits, starts, strict=True):
                fit.field, fit.network = field, network
        logger.info("step %.2f: chi2 = %s", fraction, np.round(self.chi2(), 3))
        return fraction

    def chi2(self) -> list[float]:
        """Mean chi-squared of the defocused images of each visit."""
        return [mean_defocused(fit.images, fit.chi2()) for fit in self.fits]


class _JointProblem:
    """Quadratic approximation of a joint fit about its current maps and fields.

    The small unknowns are the coefficients of all maps, followed by those of each visit.
    """

    def __init__(self, joint: LensMapFit):
        self.joint = joint
        self.parts = [LinearProblem(fit, joint.smoothing) for fit in joint.fits]
        n_terms = len(joint.expected_nm)
        n_maps = n_terms * len(DEFOCUS_LENSES)
        self.starts = np.cumsum([n_maps, *(len(part.columns) for part in self.parts)])
        n_small = self.starts[-1]
        self.small_gradient = np.zeros(n_small)
        curvature = np.zeros((n_small, n_small))
        # For each image: its visit, its place in the visit, the small unknowns that change
        # it, and the change per unit of each.
        self.blocks = []
        for visit, part in enumerate(self.parts):
            first = self.starts[visit]
            self.small_gradient[first : self.starts[visit + 1]] = part.small_gradient
            for index, image in enumerate(part.fit.images):
                own = [i for i, column in enumerate(part.columns) if column[index] is not None]
                unknowns = [first + i for i in own]
                columns = [part.columns[i][index].astype(np.float32).ravel() for i in own]
                if image.lens != "PUPIL":
                    changes, gradient = _differentiate_map(part, index)
                    start = n_terms * DEFOCUS_LENSES.index(image.lens)
                    unknowns += range(start, start + n_terms)
                    columns += changes
                    self.small_gradient[start : start + n_terms] += gradient
                columns, unknowns = np.stack(columns), np.array(unknowns)
                curvature[np.ix_(unknowns, unknowns)] += columns @ columns.T
                self.blocks.append((visit, index, unknowns, columns))
        self.weight = np.tile(joint.expected_nm**-2, len(DEFOCUS_LENSES))
        curvature[np.arange(n_maps), np.arange(n_maps)] += self.weight
        self.small_gradient[:n_maps] -= self.weight * joint.maps.coefficients_nm.ravel()
        scale = np.sqrt(np.diag(curvature)) + 1e-30
        scaled = curvature / np.outer(scale, scale) + 1e-9 * np.eye(n_small)
        self.small_inverse = np.linalg.pinv(scaled, rcond=1e-11) / np.outer(scale, scale)

    def split(self, small: np.ndarray) -> list[np.ndarray]:
        """Small unknowns of each visit, without the maps."""
        return np.split(small, self.starts[:-1])[1:]

    def solve(self, n_steps: int) -> tuple[list[list[np.ndarray]], np.ndarray]:
        """Run conjugate gradients on the fields of all visits, with the rest eliminated."""
        gradient = [g for part in self.parts for g in part.gradient]
        shared = self._pull(self._combine(self.small_inverse @ self.small_gradient))
        reduced = [g - s for g, s in zip(gradient, shared, strict=True)]

        def curvature(fields):
            images = self._push(fields)
            known = self._combine(self.small_inverse @ self._overlap(images))
            rest = [
                [image - other for image, other in zip(*pair, strict=True)]
                for pair in zip(images, known, strict=True)
            ]
            penalties = self._each_visit(LinearProblem._penalty, fields)
            return [d + p for d, p in zip(self._pull(rest), penalties, strict=True)]

        inverses = [_Preconditioner(part.fit, part.smoothing) for part in self.parts]

        def precondition(fields):
            pairs = zip(inverses, _pairs(fields), strict=True)
            return [m for inverse, pair in pairs for m in inverse(pair)]

        fields = _conjugate_gradients(curvature, reduced, precondition, n_steps)
        overlap = self._overlap(self._push(fields))
        return _pairs(fields), self.small_inverse @ (self.small_gradient - overlap)

    def slope(self, fields, small) -> float:
        """Rate of change of the objective along a step."""
        along = sum(_dot(p.gradient, own) for p, own in zip(self.parts, fields, strict=True))
        return -2 * (along + float(self.small_gradient @ small))

    def objective(self) -> float:
        """Chi-squared plus penalties, for the current fields and maps."""
        coefficients = self.joint.maps.coefficients_nm.ravel()
        total = sum(part.objective() for part in self.parts)
        return total + float(self.weight @ coefficients**2)

    def _each_visit(self, function, fields) -> list[np.ndarray]:
        pairs = zip(self.parts, _pairs(fields), strict=True)
        return [m for part, pair in pairs for m in function(part, pair)]

    def _push(self, fields) -> list[list[np.ndarray]]:
        return [p._push(pair) for p, pair in zip(self.parts, _pairs(fields), strict=True)]

    def _pull(self, images) -> list[np.ndarray]:
        pairs = zip(self.parts, images, strict=True)
        return [m for part, own in pairs for m in part._pull_back(part.fast, own)[:2]]

    def _overlap(self, images) -> np.ndarray:
        overlap = np.zeros(self.starts[-1])
        for visit, index, unknowns, columns in self.blocks:
            overlap[unknowns] += columns @ images[visit][index].ravel()
        return overlap

    def _combine(self, small) -> list[list[np.ndarray]]:
        images = [[None] * len(part.residuals) for part in self.parts]
        for visit, index, unknowns, columns in self.blocks:
            image = small[unknowns].astype(np.float32) @ columns
            images[visit][index] = image.reshape(self.parts[visit].residuals[index].shape)
        return images


def _pairs(fields: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Group the maps of all visits into wavefront and amplitude of each."""
    return [fields[i : i + 2] for i in range(0, len(fields), 2)]


def _differentiate_map(part: LinearProblem, index: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Change of one image for a nanometer of each map term, and the exact gradient.

    As in `LinearProblem`, the gradient comes from the full model. The changes, which go into
    the curvature, use a single wavelength.
    """
    network, lens = part.fit.network, part.fit.images[index].lens
    row, column = network.beam_shifts()[DEFOCUS_LENSES.index(lens)]

    # Carry the residual back to the glass, where a map term multiplies the light.
    paths, response = part.exact[index]
    samples = response.adjoint(part.scales[index] * part.residuals[index])
    pull = 0.0
    for path in paths:
        back = path.layer.back_to_glass(path.focal * samples)
        product = (back.conj() * _light_on_glass(path.layer, path.field)).imag
        pull = pull - 2 * path.weight * path.wavenumber * product

    (path,), response = part.fast[index]
    layer = path.layer
    turned = 1j * np.float32(path.wavenumber) * _light_on_glass(layer, path.field)
    radii = layer.radii[:, None] + row, layer.radii[None, :] + column
    columns, gradient = [], []
    for term in iterate_terms(*radii, network.calibration.lens_maps.order):
        gradient.append(float(np.vdot(term, pull)))
        focal = layer.from_glass(term * turned)
        product = path.focal.real * focal.real + path.focal.imag * focal.imag
        image = part.scales[index] * response.forward(2 * product)
        columns.append(image.astype(np.float32).ravel())
    return columns, np.array(gradient)


def _light_on_glass(layer, pupil: np.ndarray) -> np.ndarray:
    """Field behind a lens with a map."""
    return (1 + layer.change) * (layer.onto_glass @ pupil @ layer.onto_glass.T)
