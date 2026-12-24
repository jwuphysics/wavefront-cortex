"""NIRCam weak-lens constants, the JWST pupil, and the F212N bandpass.

The pupil map and filter curve are read from the ``jwst-camino`` package so that
both codes start from the same description of the telescope.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

import astropy.units as u
import numpy as np
from astropy.io import fits
from scipy.integrate import cumulative_trapezoid
from skimage import measure

LENSES = ("WLP8", "WLM8")
"""Order of the two weak lenses along the first axis of every image array."""

PIXEL_PITCH_M = 18e-6
PUPIL_DIAMETER_M = 6.603464

PIXEL_SCALE_ARCSEC = 0.031
"""Nominal short-wavelength pixel scale. Departures from it are calibrated."""

FOCAL_LENGTH_M = PIXEL_PITCH_M / (PIXEL_SCALE_ARCSEC * u.arcsec).to_value(u.rad)

NOMINAL_DEFOCUS_M = {"WLP8": 0.043, "WLM8": -0.043}
"""Focal-plane shift equivalent to each lens, as adopted by camino (Ray et al. 2026)."""

_PUPIL_FILE = "jwst_pupil_flight_npix1024.fits"
_BANDPASS_FILE = "F212N.dat"

# The map runs from 0 to 256. Keeping only pixels at the maximum drops partly shadowed
# edges, which matches how camino uses the same file.
_FULLY_ILLUMINATED = 256


@dataclass(frozen=True)
class Pupil:
    """JWST entrance pupil on a square grid.

    Attributes
    ----------
    amplitude : ndarray
        Transmitted amplitude, normalized to unit total power.
    mask : ndarray of bool
        True wherever any light is transmitted.
    segments : ndarray of int
        Label of each connected mirror piece, 0 outside the mirror. Four mirrors
        are divided by the secondary-mirror struts, so there are more labels than
        mirrors.
    coordinate_m : ndarray
        Pixel-center coordinate along either axis, in meters.
    """

    amplitude: np.ndarray
    mask: np.ndarray
    segments: np.ndarray
    coordinate_m: np.ndarray


def _camino_data(filename: str):
    return files("camino").joinpath("data", filename)


def pupil_path() -> str:
    """Return the path of the pupil map distributed with camino."""
    return str(_camino_data(_PUPIL_FILE))


def load_pupil(n_pixels: int = 256) -> Pupil:
    """Load the JWST pupil, binned to ``n_pixels`` on a side.

    Parameters
    ----------
    n_pixels : int
        Output size. Must divide the 1024-pixel native map exactly.

    Returns
    -------
    Pupil
    """
    native = np.asarray(fits.getdata(pupil_path()), dtype=float) >= _FULLY_ILLUMINATED
    factor, remainder = divmod(native.shape[0], n_pixels)
    if remainder:
        raise ValueError(f"n_pixels={n_pixels} does not divide {native.shape[0]}")

    blocks = (n_pixels, factor, n_pixels, factor)
    amplitude = native.astype(float).reshape(blocks).mean(axis=(1, 3))
    mask = amplitude > 0

    # Labels are assigned before binning because the gaps between segments are
    # narrower than one binned pixel, and neighboring mirrors would merge.
    native_labels = measure.label(native, connectivity=2)
    in_block = native_labels.reshape(blocks).transpose(0, 2, 1, 3)
    in_block = in_block.reshape(n_pixels, n_pixels, -1)
    counts = np.stack(
        [(in_block == label).sum(axis=-1) for label in range(1, native_labels.max() + 1)]
    )
    segments = np.where(mask, counts.argmax(axis=0) + 1, 0)

    pixel_m = PUPIL_DIAMETER_M / n_pixels
    coordinate_m = (np.arange(n_pixels) - (n_pixels - 1) / 2) * pixel_m
    return Pupil(
        amplitude=amplitude / np.sqrt(np.sum(amplitude**2)),
        mask=mask,
        segments=segments,
        coordinate_m=coordinate_m,
    )


def load_bandpass(n_wavelengths: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Sample the F212N filter in equal-width wavelength bins.

    Parameters
    ----------
    n_wavelengths : int
        Number of monochromatic samples.

    Returns
    -------
    wavelengths_m : ndarray
        Bin centers in meters.
    weights : ndarray
        Fraction of the transmitted light in each bin.
    """
    table = np.loadtxt(_camino_data(_BANDPASS_FILE))
    wavelength_m = (table[:, 0] * u.AA).to_value(u.m)
    throughput = table[:, 1]

    # Interpolating the running integral splits the samples that fall on a bin edge.
    # Selecting samples by comparison instead would let rounding decide their bin.
    edges = np.linspace(wavelength_m.min(), wavelength_m.max(), n_wavelengths + 1)
    running = cumulative_trapezoid(throughput, wavelength_m, initial=0)
    weights = np.diff(np.interp(edges, wavelength_m, running))
    return (edges[1:] + edges[:-1]) / 2, weights / weights.sum()
