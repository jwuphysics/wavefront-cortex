"""Closed-form propagation weights for the CGI lenses.

A paraxial system with ray matrix ``[[A, B], [C, D]]`` turns the pupil field into a magnified
copy of itself that has traveled a distance B/A in free space. That step separates into one
matrix per image axis, and each matrix element is a difference of two Fresnel integrals. The
same formula therefore covers the pupil image, which has barely propagated, and the strongly
defocused star images.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf, fresnel

from .instrument import PIXEL_PITCH_M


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
