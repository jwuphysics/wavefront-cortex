"""Compare and display wavefront maps."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion

from .instrument import Pupil


def segment_interiors(pupil: Pupil, margin: int = 2) -> np.ndarray:
    """Return a mask of fully illuminated pixels away from every edge.

    Edge pixels are only partly illuminated, so their fitted wavefront is poorly
    constrained and would dominate a comparison between maps.

    Parameters
    ----------
    pupil : Pupil
    margin : int
        Pixels to remove along each edge.

    Returns
    -------
    ndarray of bool
    """
    illuminated = pupil.amplitude > 0.999 * pupil.amplitude.max()
    if margin == 0:
        # SciPy reads zero iterations as "repeat until nothing changes", which erodes the
        # whole mirror.
        return illuminated
    return binary_erosion(illuminated, iterations=margin)


def remove_alignment(
    opd_nm: np.ndarray, pupil: Pupil, region: np.ndarray, focus: bool = True
) -> np.ndarray:
    """Subtract the piston, tilt, and focus that a pair cannot measure by itself.

    Tilt is indistinguishable from pointing, and focus from an error in the weak lenses'
    defocus.

    Parameters
    ----------
    opd_nm : ndarray
        Wavefront map.
    pupil : Pupil
    region : ndarray of bool
        Pixels used to fit the subtracted terms.
    focus : bool
        Also subtract focus.

    Returns
    -------
    ndarray
        Corrected map over the whole grid.
    """
    x = np.broadcast_to(pupil.coordinate_m[None, :], opd_nm.shape)
    y = np.broadcast_to(pupil.coordinate_m[:, None], opd_nm.shape)
    terms = [np.ones(opd_nm.shape), x, y]
    if focus:
        terms.append(x**2 + y**2)
    design = np.stack(terms, axis=-1)
    solution = np.linalg.lstsq(design[region], opd_nm[region], rcond=None)[0]
    return opd_nm - design @ solution


def rms_difference(first_nm: np.ndarray, second_nm: np.ndarray, pupil: Pupil) -> float:
    """RMS difference between two maps, ignoring piston, tilt, and focus.

    Parameters
    ----------
    first_nm, second_nm : ndarray
        Wavefront maps.
    pupil : Pupil

    Returns
    -------
    float
        RMS over segment interiors, in nanometers.
    """
    region = segment_interiors(pupil)
    difference = remove_alignment(first_nm - second_nm, pupil, region)
    return float(np.sqrt(np.mean(difference[region] ** 2)))
