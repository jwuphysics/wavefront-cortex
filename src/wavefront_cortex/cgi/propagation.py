"""Closed-form propagation weights for the CGI lenses.

A paraxial system with ray matrix ``[[A, B], [C, D]]`` turns the pupil field into a magnified
copy of itself that has traveled a distance B/A in free space. That step separates into one
matrix per image axis, and each matrix element is a difference of two Fresnel integrals. The
same formula therefore covers the pupil image, which has barely propagated, and the strongly
defocused star images.

The pupil lens also has spherical aberration. Its light takes one step to the lens and another
to the detector, with the phase of the aberration in between. The defocus lenses can have maps
of their aberrations, which are applied in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse.linalg import svds
from scipy.special import erf, fresnel

from .aberration import LensPhase
from .instrument import PIXEL_PITCH_M, PUPIL_DIAMETER_M
from .lens_maps import EXTENT, FADE

LENS_RADIUS_M = 2.7 * PUPIL_DIAMETER_M / 2
"""Light farther from the axis of the lens is ignored. It hardly reaches the images."""

_TAPER_M = 0.25 * PUPIL_DIAMETER_M / 2

_MAP_EDGE = EXTENT + FADE


def fresnel_weights(
    output_m: np.ndarray,
    input_m: np.ndarray,
    distance_m: float,
    wavelength_m: float,
    band: float,
) -> np.ndarray:
    """Free-space propagation kernel, limited to spatial frequencies below ``band``.

    The band limit is the Nyquist frequency of the input grid. Without it, the sampled kernel
    would add false copies of the pupil wherever its phase changes by more than half a cycle
    per sample.

    Parameters
    ----------
    output_m, input_m : ndarray
        Coordinates in the output and input planes, in the same (pupil) units.
    distance_m : float
        Propagation distance. It may be negative.
    wavelength_m : float
    band : float
        Largest spatial frequency, in cycles per meter.

    Returns
    -------
    ndarray, shape (len(output_m), len(input_m))
        Complex weights per meter of input.
    """
    offset = output_m[:, None] - input_m[None, :]
    area = wavelength_m * abs(distance_m)
    root = np.sqrt(2 * area)
    s_low, c_low = fresnel(root * (-band - offset / area))
    s_high, c_high = fresnel(root * (band - offset / area))
    integral = (c_high - c_low) - 1j * (s_high - s_low)
    weights = np.exp(1j * np.pi * offset**2 / area) / root * integral
    return weights if distance_m > 0 else weights.conj()


def lens_weights(
    matrix: np.ndarray,
    pupil_m: np.ndarray,
    n_detector: int,
    oversample: int,
    wavelength_m: float,
    center_px: float = 0.0,
    magnification_error: float = 0.0,
    band: float | None = None,
) -> np.ndarray:
    """Weights that carry the pupil field to the detector along one axis.

    Parameters
    ----------
    matrix : ndarray
        Ray matrix from `wavefront_cortex.cgi.instrument.ray_matrix`.
    pupil_m : ndarray
        Pupil coordinate of every input sample.
    n_detector, oversample : int
        Detector pixels, and samples per pixel.
    wavelength_m : float
    center_px : float
        Position of the optical axis relative to the middle of the cutout.
    magnification_error : float
        Fractional change in the size of the image.
    band : float, optional
        Largest spatial frequency, in cycles per meter. The default is the Nyquist frequency
        of the pupil grid.

    Returns
    -------
    ndarray of complex64, shape (n_detector * oversample, len(pupil_m))
    """
    a, b = matrix[0]
    # The pupil image is upside down. Working in its frame flips the sign of A, so the three
    # strongest lenses share its orientation and DEFOCUS4 comes out rotated by 180 degrees.
    magnification = -a * (1 + magnification_error)
    n_samples = n_detector * oversample
    position_px = (np.arange(n_samples) - (n_samples - 1) / 2) / oversample - center_px
    step = pupil_m[1] - pupil_m[0]
    weights = fresnel_weights(
        position_px * PIXEL_PITCH_M / magnification,
        pupil_m,
        b / a,
        wavelength_m,
        band or 0.5 / step,
    )
    norm = step * np.sqrt(PIXEL_PITCH_M / oversample / abs(magnification) / step)
    return (weights * norm).astype(np.complex64)


@dataclass(frozen=True)
class LensLayer:
    """Weights that carry a field through a lens with spherical aberration.

    Attributes
    ----------
    onto_lens : ndarray of complex64, shape (n_lens, n_pupil)
        From the pupil to a plane near the lens, along either axis.
    screen : ndarray of complex64, shape (n_lens, n_lens)
        Phase of the aberration, and a smooth edge.
    rows, columns : ndarray of complex64, shape (n_samples, n_lens)
        From that plane to the detector.
    """

    onto_lens: np.ndarray
    screen: np.ndarray
    rows: np.ndarray
    columns: np.ndarray

    def forward(self, pupil: np.ndarray) -> np.ndarray:
        """Carry a field from the pupil to the detector."""
        at_lens = self.onto_lens @ pupil @ self.onto_lens.T
        return self.rows @ (self.screen * at_lens) @ self.columns.T

    def adjoint(self, focal: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `forward`."""
        at_lens = self.rows.conj().T @ focal @ self.columns.conj()
        return self.onto_lens.conj().T @ (self.screen.conj() * at_lens) @ self.onto_lens.conj()


@dataclass(frozen=True)
class IdealLensLayer:
    """Weights that carry a field through an ideal lens.

    Attributes
    ----------
    rows, columns : ndarray of complex64, shape (n_samples, n_pupil)
        From the pupil to the detector.
    """

    rows: np.ndarray
    columns: np.ndarray

    def forward(self, pupil: np.ndarray) -> np.ndarray:
        """Carry a field from the pupil to the detector."""
        return self.rows @ pupil @ self.columns.T

    def adjoint(self, focal: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `forward`."""
        return self.rows.conj().T @ focal @ self.columns.conj()


@dataclass(frozen=True)
class MappedLensLayer:
    """Weights that carry a field through a lens with a map of its aberration.

    The aberration is added to the light that an ideal lens passes. The map ends at a finite
    radius, and this way no light is lost beyond it.

    Attributes
    ----------
    ideal : IdealLensLayer
        The lens without its aberration.
    onto_glass : ndarray of complex64, shape (n_glass, n_pupil)
        From the pupil to the glass, along either axis.
    change : ndarray of complex64, shape (n_glass, n_glass)
        Phase factor of the aberration, minus one.
    rows, columns : ndarray of complex64, shape (n_samples, n_glass)
        From the glass to the detector.
    radii : ndarray, shape (n_glass,)
        Position on the glass along either axis, in pupil radii.
    wavelength_m : float
    """

    ideal: IdealLensLayer
    onto_glass: np.ndarray
    change: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    radii: np.ndarray
    wavelength_m: float

    def with_path(self, path_nm: np.ndarray) -> MappedLensLayer:
        """Return a copy with another map of optical path on the glass."""
        phase = 2e-9 * np.pi * path_nm / self.wavelength_m
        return replace(self, change=np.expm1(1j * phase).astype(np.complex64))

    def forward(self, pupil: np.ndarray) -> np.ndarray:
        """Carry a field from the pupil to the detector."""
        on_glass = self.onto_glass @ pupil @ self.onto_glass.T
        return self.ideal.forward(pupil) + self.from_glass(self.change * on_glass)

    def adjoint(self, focal: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `forward`."""
        on_glass = self.change.conj() * self.back_to_glass(focal)
        back = self.onto_glass.conj().T @ on_glass @ self.onto_glass.conj()
        return self.ideal.adjoint(focal) + back

    def from_glass(self, on_glass: np.ndarray) -> np.ndarray:
        """Carry a field from the glass to the detector."""
        return self.rows @ on_glass @ self.columns.T

    def back_to_glass(self, focal: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `from_glass`."""
        return self.rows.conj().T @ focal @ self.columns.conj()

    def simplify(self, n_products: int) -> SeparableLensLayer:
        """Replace the map by a few products of row and column factors, which are faster.

        The factors come from a singular value decomposition that favors the well-lit part of
        the lens.
        """
        if not self.change.any():
            return SeparableLensLayer(self.ideal.rows[None], self.ideal.columns[None], self)
        faint = np.exp((1.1 - np.abs(self.radii)) / 0.3)
        weight = np.clip(faint, 0.03, 1)
        weighted = self.change * np.outer(weight, weight)
        left, size, right = svds(weighted, k=n_products, v0=np.ones(len(weight)))
        factors = (
            left * np.sqrt(size) / weight[:, None],
            right.T * np.sqrt(size) / weight[:, None],
        )
        rows, columns = (
            [ideal, *((onward * factor) @ self.onto_glass for factor in side.T)]
            for ideal, onward, side in zip(
                (self.ideal.rows, self.ideal.columns),
                (self.rows, self.columns),
                factors,
                strict=True,
            )
        )
        return SeparableLensLayer(
            np.stack(rows).astype(np.complex64), np.stack(columns).astype(np.complex64), self
        )


@dataclass(frozen=True)
class SeparableLensLayer:
    """Weights of a lens whose aberration is a sum of products of row and column factors.

    Attributes
    ----------
    rows, columns : ndarray of complex64, shape (n_products, n_samples, n_pupil)
        From the pupil to the detector, one pair for each product.
    full : MappedLensLayer
        The layer that this one approximates.
    """

    rows: np.ndarray
    columns: np.ndarray
    full: MappedLensLayer

    def forward(self, pupil: np.ndarray) -> np.ndarray:
        """Carry a field from the pupil to the detector."""
        pairs = zip(self.rows, self.columns, strict=True)
        return sum(rows @ (pupil @ columns.T) for rows, columns in pairs)

    def adjoint(self, focal: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `forward`."""
        pairs = zip(self.rows, self.columns, strict=True)
        return sum(rows.conj().T @ (focal @ columns.conj()) for rows, columns in pairs)


def ideal_lens_layer(
    matrix: np.ndarray,
    pupil_m: np.ndarray,
    n_detector: int,
    oversample: int,
    wavelength_m: float,
    centers_px: tuple[float, float] = (0.0, 0.0),
    magnification_error: float = 0.0,
) -> IdealLensLayer:
    """Compute the weights of a lens that its ray matrix describes completely.

    The parameters are those of `lens_weights`, with one center for each axis.
    """
    settings = (pupil_m, n_detector, oversample, wavelength_m)
    rows, columns = (
        lens_weights(matrix, *settings, center, magnification_error) for center in centers_px
    )
    return IdealLensLayer(rows, columns)


def mapped_lens_layer(
    matrix: np.ndarray,
    glass_m: float,
    beam_radius_m: float,
    pupil_m: np.ndarray,
    n_detector: int,
    oversample: int,
    wavelength_m: float,
) -> MappedLensLayer:
    """Compute the weights of a lens that can have a map of its aberration.

    The map starts at zero. Set it with `MappedLensLayer.with_path`.

    Parameters
    ----------
    matrix : ndarray
        Ray matrix of the ideal lens.
    glass_m : float
        Distance from the pupil to the lens.
    beam_radius_m : float
        Radius of the pupil.
    pupil_m, n_detector, oversample, wavelength_m
        As for `lens_weights`.
    """
    step = pupil_m[1] - pupil_m[0]
    n_half = int(_MAP_EDGE * beam_radius_m / step) + 1
    glass_axis = (np.arange(2 * n_half) - n_half + 0.5) * step
    onto_glass = fresnel_weights(glass_axis, pupil_m, glass_m, wavelength_m, 0.5 / step)
    settings = (n_detector, oversample, wavelength_m)
    onward = ideal_lens_layer(
        matrix @ np.array([[1.0, -glass_m], [0.0, 1.0]]), glass_axis, *settings
    )
    return MappedLensLayer(
        ideal=ideal_lens_layer(matrix, pupil_m, *settings),
        onto_glass=(onto_glass * step).astype(np.complex64),
        change=np.zeros((len(glass_axis),) * 2, np.complex64),
        rows=onward.rows,
        columns=onward.columns,
        radii=glass_axis / beam_radius_m,
        wavelength_m=wavelength_m,
    )


def lens_layer(
    matrix: np.ndarray,
    phase: LensPhase,
    strength: float,
    offset_m: tuple[float, float],
    pupil_m: np.ndarray,
    n_detector: int,
    oversample: int,
    wavelength_m: float,
    centers_px: tuple[float, float] = (0.0, 0.0),
    magnification_error: float = 0.0,
) -> LensLayer:
    """Compute the weights of a lens with spherical aberration.

    Parameters
    ----------
    matrix : ndarray
        Ray matrix of the ideal lens.
    phase : LensPhase
        From `wavefront_cortex.cgi.aberration.lens_phase`.
    strength : float
        Factor for the phase.
    offset_m : tuple of float
        Row and column of the lens's axis, relative to the middle of the pupil grid.
    pupil_m, n_detector, oversample, wavelength_m, magnification_error
        As for `lens_weights`.
    centers_px : tuple of float
        Position of the optical axis on the detector for each axis, as for `lens_weights`.

    Returns
    -------
    LensLayer
    """
    step = pupil_m[1] - pupil_m[0]
    n_half = int((LENS_RADIUS_M + _TAPER_M) / step) + 1
    lens_m = (np.arange(2 * n_half) - n_half + 0.5) * step
    onto_lens = fresnel_weights(lens_m, pupil_m, phase.plane_m, wavelength_m, 0.5 / step)

    rows, columns = lens_m - offset_m[0], lens_m - offset_m[1]
    path = strength * np.interp(np.hypot(rows[:, None], columns), phase.height_m, phase.path_m)
    edge = (np.hypot(lens_m[:, None], lens_m) - LENS_RADIUS_M) / _TAPER_M
    taper = (1 + np.cos(np.pi * np.clip(edge, 0, 1))) / 2

    onward = matrix @ np.array([[1.0, -phase.plane_m], [0.0, 1.0]])
    rest = ideal_lens_layer(
        onward, lens_m, n_detector, oversample, wavelength_m, centers_px, magnification_error
    )
    return LensLayer(
        onto_lens=(onto_lens * step).astype(np.complex64),
        screen=(taper * np.exp(2j * np.pi * path / wavelength_m)).astype(np.complex64),
        rows=rest.rows,
        columns=rest.columns,
    )


@dataclass(frozen=True)
class DetectorLayer:
    """Weights that turn light at the samples into the signal of the pixels.

    Attributes
    ----------
    rows, columns : ndarray of float32, shape (n_detector, n_samples)
        They differ because charge is delayed only along the detector rows.
    """

    rows: np.ndarray
    columns: np.ndarray

    def forward(self, light: np.ndarray) -> np.ndarray:
        """Turn light at the samples into an image."""
        return self.rows @ light @ self.columns.T

    def adjoint(self, image: np.ndarray) -> np.ndarray:
        """Apply the adjoint of `forward`."""
        return self.rows.T @ image @ self.columns


def pixel_response(n_detector: int, oversample: int, variance_px2: float) -> np.ndarray:
    """Matrix that integrates samples over square pixels blurred by a Gaussian.

    Parameters
    ----------
    n_detector, oversample : int
    variance_px2 : float
        Gaussian variance along one axis, from charge diffusion and pointing jitter.

    Returns
    -------
    ndarray of float32, shape (n_detector, n_detector * oversample)
    """
    n_samples = n_detector * oversample
    samples = (np.arange(n_samples) - (n_samples - 1) / 2) / oversample
    pixels = np.arange(n_detector) - (n_detector - 1) / 2
    distance = pixels[:, None] - samples[None, :]
    if variance_px2 <= 1e-6:
        return (np.abs(distance) < 0.5).astype(np.float32)
    root = np.sqrt(2 * variance_px2)
    response = erf((distance + 0.5) / root) - erf((distance - 0.5) / root)
    return (response / 2).astype(np.float32)
