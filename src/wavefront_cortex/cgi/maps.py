"""Compare CGI wavefront maps, scale by scale."""

from __future__ import annotations

import numpy as np
from scipy import fft

from .aperture import GRID_HALF_WIDTH

BANDS = ((0, 3), (3, 9), (9, 23), (23, 40), (40, 60), (60, 80))
"""Ranges of spatial frequency in cycles per pupil.

The narrow-field dark hole covers 3-9 cycles per pupil, and the deformable mirrors control up
to 23. The defocused images hold little information beyond about 100, where maps are mostly
noise.
"""


def band_limit(values: np.ndarray, high: float, low: float = 0.0) -> np.ndarray:
    """Keep the spatial frequencies between two limits.

    Parameters
    ----------
    values : ndarray
        Real or complex map on the pupil grid, with zeros where there is no data.
    high, low : float
        Limits in cycles per pupil.

    Returns
    -------
    ndarray
    """
    size = len(values)
    # The grid is wider than the pupil, so one cycle across the grid is less than one here.
    frequency = fft.fftfreq(size, 1 / size) / GRID_HALF_WIDTH
    radius = np.hypot(frequency[:, None], frequency[None, :])
    filtered = fft.ifft2(fft.fft2(values) * ((radius >= low) & (radius < high)))
    return filtered if np.iscomplexobj(values) else filtered.real


def rms_by_band(values: np.ndarray, region: np.ndarray, bands=BANDS) -> np.ndarray:
    """RMS of a map in each range of spatial frequency.

    Parameters
    ----------
    values : ndarray
    region : ndarray of bool
        Samples to include.
    bands : sequence of tuple
        Limits of each band in cycles per pupil. To get the RMS over several bands, pass one
        band that spans them. Squares do not quite add up, because the pupil has edges.

    Returns
    -------
    ndarray
    """
    inside = np.where(region, values - values[region].mean(), 0)
    return np.array([band_limit(inside, high, low)[region].std() for low, high in bands])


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
